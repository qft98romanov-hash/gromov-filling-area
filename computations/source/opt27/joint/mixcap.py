from pathlib import Path
from types import SimpleNamespace
import sys,json,time,os
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize._highspy._core import _Highs
here=Path(__file__).resolve().parent;root=here.parents[1]/'opt26'/'fuse'
start=time.monotonic();h=_Highs()
for k,v in [('log_to_console',False),('threads',1),('presolve','off'),('dual_feasibility_tolerance',1e-9),('primal_feasibility_tolerance',1e-9)]: h.setOptionValue(k,v)
seed=np.load(Path(os.getenv('SEED',root/'primal3_candidate.npz'))); nv=368; dlist=[]
for i in range(3):
 s=np.load(root/f'data{i}.npz');d=SimpleNamespace(**{k:s[k] for k in s});d.n=int(d.n);d.m=len(d.rr);d.j,d.k=np.triu_indices(d.n,1);d.dg=np.arange(d.n);d.r=np.arange(d.m);d.level=i;d.ids[d.ids<0]=nv;d.mult=1./np.maximum(d.den,1);d.mult[d.den==0]=0;d.cols=d.ids[d.rr];d.mults=d.mult[d.rr];d.dn=seed[f'd{i}'].copy();d.dn/=d.dn.sum(1)[:,None];dlist.append(d)
d=dlist[-1];o=np.zeros(nv+1);np.add.at(o,d.ids,d.mult*d.weight);obj=o[:-1]*np.pi**2/(128*d.n**2)

import bisect
sys.path.insert(0,str(root/'oriented'));from weights import geometric_weights,key
spec=json.loads((root/'oriented'/'joint_fixed-L2.json').read_text());g=spec['grid'];n=56;labs=[bisect.bisect_right(g,4*n-abs(8*i-4))-1 for i in range(n)];keys={k:i for i,k in enumerate(sorted(geometric_weights(n,g)[0]))}
pairs=list(zip(*np.triu_indices(57,1)));ids=[];mult=[]
for a,b in pairs:
 if b==n:ids.append(312+a);mult.append(1.)
 else:
  v=keys[key(n,b-a,labs[a],labs[b],len(g)-1)];ids.append(d.ids[v]);mult.append(d.mult[v])
q=SimpleNamespace(n=57,level=3,m=1);q.ids=np.array(ids);q.mult=np.asarray(mult);q.j,q.k=np.triu_indices(q.n,1);q.dg=np.arange(q.n);q.rr=np.arange(len(ids))[None,:];q.cols=q.ids[q.rr];q.mults=q.mult[q.rr];q.dn=np.full((1,q.n),1/q.n);dlist.append(q)
sg=np.ones(56);sg[0]=-1;obj[312:]=-sg*np.pi**2/112
x=np.r_[seed['x'][:312],np.zeros(56)];prior=x.copy();best=float(obj@x);bestx=x.copy();uid=np.arange(nv,dtype=np.int32)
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
for fname in ['deliverable/upper312.json','dual2_bound.json','dual3_bound.json','dual4_bound.json','deliverable/upper368.json']:
 for i,k,v,du in json.loads((root/fname).read_text())['rows']:
  if i>3:continue
  d=dlist[i];v=np.array(v)/1e5; b=v[d.j,0]*v[d.k,1]-v[d.j,1]*v[d.k,0];add(convert(d,np.array([k]),b[None,:]))

def matrix(d,w):
 H=np.zeros((w.shape[0],d.n,d.n),dtype=complex);H[:,d.j,d.k]=w*.5j;H+=H.conj().transpose(0,2,1);return H

def fixednorm(H,dg,dn):
 sq=np.sqrt(1/dn)
 return -np.linalg.eigvalsh(H*sq[:,:,None]*sq[:,None,:])[:,0]

def opt_block(d,H,origin):
 m=len(H);ids=np.arange(m)
 row=origin.copy();startmu=.00013;end=8.e-8
 vals=np.linalg.eigvalsh(H+np.eye(d.n)[None,:,:]*row[:,None,:])[:,0];row+=np.maximum(0,-vals+startmu)[:,None]+startmu*.95
 # logarithmic barrier yields a valid correlation witness after normalization
 if d.level==3:
  startmu=.02; row=np.abs(H).sum(2)+startmu;path=np.geomspace(startmu,end,11)
 else:path=[startmu,startmu/6,startmu/36,end]
 for mu in path:
  for it in range(15):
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
pen=float(os.getenv('PEN','5'))*np.ones(nv);pen[312:]*=12
from scipy.optimize import linprog
pool_x=[];pool_d=[];pool_u=[];bests=[]
for it in range(int(os.getenv('NITER','100'))):
 saved=[]; mx=0;lb=0;performed=0
 for d in dlist:
  w0=np.r_[x,0][d.ids]*d.mult;w=w0[d.rr];H=matrix(d,w);score=fixednorm(H,d.dg,d.dn);scores=score.copy();rows=d.dn.copy()
  target=.997 if it==0 else .99988;inds=np.flatnonzero(score>target) if d.level<3 else np.array([0])
  if it>0 and len(inds)>int(os.getenv('MAXROW','750')):inds=inds[np.argsort(score[inds])[-int(os.getenv('MAXROW','750')):]]
  for q in np.array_split(inds,max(1,(len(inds)+109)//110)):
   if not len(q):continue
   row,b=opt_block(d,H[q].copy(),d.dn[q]*score[q,None]);ns=row.sum(1);sel=ns<scores[q];rows[q[sel]]=row[sel]/ns[sel,None];scores[q[sel]]=ns[sel]
   A=convert(d,q,b);lower=A@x; lb=max(lb,lower.max()); good=lower>(.9976 if it==0 else .99993);add(A[good]);performed+=len(q)
  # Refresh diagonal estimates, retaining better witnesses
  d.dn=rows;mx=max(mx,scores.max());saved.append(scores[:,None]*rows)
 val=obj@x;score=val/mx
 # Optimize convex combinations using the independent trace budget of every pattern.
 pool_x.append(x.copy());pool_u.append(np.concatenate([mat.sum(1) for mat in saved]));pool_d.append([mat.astype(np.float32) for mat in saved]);bests.append(val)
 wmix=np.zeros(len(pool_x));wmix[-1]=1/mx
 if it>0:
  U=np.asarray(pool_u);relevant=U.max(0)>.988
  lp=linprog(-np.array(bests),A_ub=U[:,relevant].T,b_ub=np.ones(np.count_nonzero(relevant)),bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if lp.success:
   lm=np.maximum(0,lp.x);wv=lm/np.max(lm@U)
   if wv@bests>score:wmix=wv;score=wv@bests
 if score>best+1e-12:
  best=score;bestx=wmix@np.array(pool_x);out=dict(x=bestx,area=best,worst=1.)
  active_contributors=np.where(wmix>0)[0]
  for di,d in enumerate(dlist):
   ds=sum(wmix[q]*pool_d[q][di].astype(float) for q in active_contributors);ds/=ds.sum(1)[:,None];out[f'd{d.level}']=ds
  np.savez(here/(os.getenv('OUT','candidate')+'.npz'),**out)
 if len(pool_x)>45:
  keep=[i for i in range(len(pool_x)) if wmix[i]>1e-8 or i>=len(pool_x)-16];pool_x=[pool_x[i] for i in keep];pool_u=[pool_u[i] for i in keep];pool_d=[pool_d[i] for i in keep];bests=[bests[i] for i in keep]
 print(it,'best %.10f curr %.10f ub %.10f norm %.8f ranklb %.8f rows %d cut %d sec %.1f'%(best,score,val,mx,lb,performed,count,time.monotonic()-start),flush=True)
 coeff=vstack(cuts,format='csc');P=diags(pen,format='csc');q=-obj-pen*bestx
 st=clarabel.DefaultSolver(P,q,coeff,np.ones(coeff.shape[0]),[clarabel.NonnegativeConeT(coeff.shape[0])],params)
 sol=st.solve();v=np.asarray(sol.x)
 x=.8*v+.2*bestx if it%5!=4 else .35*v+.65*bestx
 if it%4==3:
  use=np.nonzero(np.asarray(sol.z)>1.e-7)[0];cuts=[coeff[use].tocsr()]
 if it in (16,40,70,120):pen*=.8
