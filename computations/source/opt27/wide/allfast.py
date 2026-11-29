from pathlib import Path
from types import SimpleNamespace
import sys,json,time,os
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize._highspy._core import _Highs
here=Path(__file__).resolve().parent;root=here.parents[1]/'opt26'/'fuse'
start=time.monotonic();h=_Highs()
for k,v in [('log_to_console',False),('threads',1),('presolve','off'),('dual_feasibility_tolerance',1e-9),('primal_feasibility_tolerance',1e-9)]: h.setOptionValue(k,v)
db=here/'newsrc'; nv=356; dlist=[]; ref=np.zeros(nv); dsref=[]
for i in range(3):
 s=np.load(db/f'data{i}.npz');d=SimpleNamespace(**{k:s[k] for k in s});d.n=int(d.n);d.m=len(d.rr);d.j,d.k=np.triu_indices(d.n,1);d.dg=np.arange(d.n);d.r=np.arange(d.m);d.level=i;d.ids[d.ids<0]=nv;d.mult=1./np.maximum(d.den,1);d.mult[d.den==0]=0;d.cols=d.ids[d.rr];d.mults=d.mult[d.rr];d.dn=d.diag.copy();d.dn/=d.dn.sum(1)[:,None];sel=(d.den==1);ref[d.ids[sel]]=d.original[sel]; dlist.append(d)
seed={'x':ref.copy()}
if os.getenv('SEED'):
 seed=np.load(os.environ['SEED']);
 for iii,d in enumerate(dlist): d.dn=seed[f'd{iii}'].copy()
d=dlist[-1];o=np.zeros(nv+1);np.add.at(o,d.ids,d.mult*d.weight);obj=o[:-1]*np.pi**2/(128*d.n**2)
x=seed['x'].copy();prior=x.copy();best=float(obj@x);bestx=x.copy();uid=np.arange(nv,dtype=np.int32)
rad=float(os.getenv('RAD','.0008'));lo=bestx-rad;hi=bestx+rad
h.addVars(nv,lo,hi);h.changeColsCost(nv,uid,-obj)
cuts=[]
count=0
def add(A):
 global count
 if len(A)==0:return
 a=csr_matrix(A);cuts.append(a);n=a.shape[0];h.addRows(n,np.full(n,-np.inf),np.ones(n),a.nnz,a.indptr,a.indices,a.data);count+=n

def convert(d,q,B):
 a=np.zeros((len(q),nv+1));np.add.at(a,(np.arange(len(q))[:,None],d.cols[q]),B*d.mults[q]);return a[:,:-1]
oldrows=np.load(root/'data1.npz')['rr'];newrows={v.tobytes():j for j,v in enumerate(dlist[1].rr)};rewrite=[newrows[v.tobytes()] for v in oldrows]
for fname in ['deliverable/upper312.json','dual2_bound.json','dual3_bound.json','dual4_bound.json']:
 for i,k,v,du in json.loads((root/fname).read_text())['rows']:
  if i>2:continue
  d=dlist[i];k=rewrite[k] if i==1 else k;v=np.array(v)/1e5; b=v[d.j,0]*v[d.k,1]-v[d.j,1]*v[d.k,0];add(convert(d,np.array([k]),b[None,:]))

def matrix(d,w):
 H=np.zeros((w.shape[0],d.n,d.n),dtype=complex);H[:,d.j,d.k]=w*.5j;H+=H.conj().transpose(0,2,1);return H

def fixednorm(H,dg,dn):
 sq=np.sqrt(1/dn)
 return -np.linalg.eigvalsh(H*sq[:,:,None]*sq[:,None,:])[:,0]

def opt_block(d,H,origin):
 m=len(H);ids=np.arange(m)
 row=origin.copy();startmu=.00013;end=2.e-7
 vals=np.linalg.eigvalsh(H+np.eye(d.n)[None,:,:]*row[:,None,:])[:,0];row+=np.maximum(0,-vals+startmu)[:,None]+startmu*.95
 # logarithmic barrier yields a valid correlation witness after normalization
 for mu in [startmu,startmu/6,startmu/36,end]:
  for it in range(11):
   H[:,d.dg,d.dg]=row
   inv=np.linalg.inv(H);grad=mu*inv[:,d.dg,d.dg].real-1
   step=np.linalg.solve(mu*abs(inv)**2,grad[:,:,None])[:,:,0]
   norm=np.sqrt(np.maximum(0,np.einsum('ij,ij->i',grad,step)/mu));slow=norm>=.30
   row+=step*np.where(slow,.96/(1+norm),1)[:,None]
   if norm.max()<.12:break
 H[:,d.dg,d.dg]=row;inv=np.linalg.inv(H);w=np.sqrt(inv[:,d.dg,d.dg].real);b=-np.imag(inv[:,d.j,d.k])/(w[:,d.j]*w[:,d.k]);H[:,d.dg,d.dg]=0
 return row,b

sys.path.insert(0,str(root.parent/'rank'/'deps'));import clarabel
from scipy.sparse import vstack,diags,csc_matrix,eye
params=clarabel.DefaultSettings();params.verbose=False;params.max_threads=1;params.tol_feas=5e-9;params.tol_gap_abs=1e-8;params.tol_gap_rel=1e-8
pen=float(os.getenv('PEN','5'))*np.ones(nv)
basen=None;bdn=None;rad=.0005
for it in range(int(os.getenv('NITER','100'))):
 saved=[]; norms=[]; mx=0;lb=0;performed=0
 for d in dlist:
  w0=np.r_[x,0][d.ids]*d.mult;w=w0[d.rr];H=matrix(d,w);score=fixednorm(H,d.dg,d.dn);scores=score.copy();rows=d.dn.copy()
  target=.997 if it==0 else .99988;inds=np.flatnonzero(score>target)
  if it>0 and len(inds)>int(os.getenv('MAXROW','750')):inds=inds[np.argsort(score[inds])[-int(os.getenv('MAXROW','750')):]]
  for q in np.array_split(inds,max(1,(len(inds)+109)//110)):
   if not len(q):continue
   row,b=opt_block(d,H[q].copy(),d.dn[q]*score[q,None]);ns=row.sum(1);sel=ns<scores[q];rows[q[sel]]=row[sel]/ns[sel,None];scores[q[sel]]=ns[sel]
   A=convert(d,q,b);lower=A@x; lb=max(lb,lower.max()); good=lower>(.9976 if it==0 else .99993);add(A[good]);performed+=len(q)
  # Refresh diagonal estimates, retaining better witnesses
  d.dn=rows;mx=max(mx,scores.max());saved.append(rows);norms.append(scores)
 val=obj@x;score=val/mx
 if basen is None: basen=[u.copy() for u in norms];bdn=[t.copy() for t in saved];bx=x.copy()
 opt=-1;bt=1;bn=mx
 for t in [0.,.005,.012,.025,.05,.12,.25,.4,.65,.85,1.]:
  norm=max(((1-t)*a+t*b).max() for a,b in zip(basen,norms)); vv=(obj@bx*(1-t)+val*t)/norm
  if vv>opt:opt=vv;bt=t;bn=norm
 if opt>best+1e-12:
  t=bt;nu=[((1-t)*a+t*b)/bn for a,b in zip(basen,norms)];dd=[((1-t)*a[:,None]*ad+t*b[:,None]*td)/(bn*u[:,None]) for a,b,ad,td,u in zip(basen,norms,bdn,saved,nu)]
  best=opt;bestx=((1-t)*bx+t*x)/bn;out=dict(x=bestx,area=best,worst=bn)
  for d,dd1 in zip(dlist,dd):out[f'd{d.level}']=dd1
  bx=bestx.copy();bdn=dd;basen=nu;tmp=here/(os.getenv('OUT','candidate')+'.tmp.npz');np.savez(tmp,**out);tmp.replace(here/(os.getenv('OUT','candidate')+'.npz'))
 print(it,'best %.10f curr %.10f ub %.10f norm %.8f ranklb %.8f rows %d cut %d sec %.1f'%(best,score,val,mx,lb,performed,count,time.monotonic()-start),flush=True)
 coeff=vstack(cuts,format='csc');P=diags(pen,format='csc');q=-obj-pen*bestx
 full=vstack([coeff,eye(nv),-eye(nv)],format='csc');bb=np.r_[np.ones(coeff.shape[0]),bestx+rad,-bestx+rad]
 st=clarabel.DefaultSolver(P,q,full,bb,[clarabel.NonnegativeConeT(len(bb))],params)
 sol=st.solve();v=np.asarray(sol.x);x=bestx+(v-bestx)*[.9,.4,.75,.27,1.][it%5]
 if it%6==5:
  z=np.array(sol.z[:coeff.shape[0]]);sl=1.-coeff@bestx;use=np.flatnonzero((z>1e-8)|(sl<1e-4));cuts=[coeff[use].tocsr()]
 if it in (15,32,55,77):rad=min(.005,rad*1.8);pen*=.7
