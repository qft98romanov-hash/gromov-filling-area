"""Optimize the last 162 free weights against phase cuts from the dual problem."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,time
import numpy as np
from scipy import sparse
r=Path(__file__).resolve().parent;base=r.parent/'bulk';orig=r.parents[1]/'opt26'
sys.path.insert(0,str(orig/'rank'/'deps'));import clarabel
q=np.load(base/'fine2.npz');d=SimpleNamespace(n=56,rr=q['rr']);d.j,d.k=np.triu_indices(56,1);ids=q['ids'];den=q['den'];seed=np.load(base/'d40.npz')
x0=seed['x'].copy();v0=x0[-162:].copy();x=v0.copy();d0=seed['d2'];d0/=d0.sum(1)[:,None];nv=162
lookup=np.where(den==1,ids-(len(x0)-nv),nv);fac=np.where(den>0,x0[ids]/np.maximum(den,1),0);fac[den==1]=0
ob=np.bincount(np.maximum(lookup,0),q['weight'],minlength=nv+1)[:-1]*np.pi**2/(128*56**2);const=q['weight']@fac*np.pi**2/(128*56**2)
curves=np.r_[v0,0][lookup]+fac
top=np.load(r.parent/'upper'/'scan684-hint.npy')[-nv:];print('baseline/exterior',const+ob@x, const+ob@top,flush=True)
rng=np.random.default_rng(384);st=time.monotonic();rows=[];bs=[];nall=len(d.rr)
def planes(p,field):
 a=np.zeros((len(p),nv+1));np.add.at(a,(np.arange(len(p))[:,None],lookup[p]),field)
 return a[:,:-1],1-np.sum(fac[p]*field,axis=1)
def phase_import():
 z=json.loads((r.parent/'upper'/'stable'/'full684.json').read_text());rr=[];vv=[]
 labs=np.fromfile(base/'fine2.bin',dtype='uint8').reshape(-1,56)
 for l,i,lab,vec,y in z['rows']:
  if l==2:
   assert np.array_equal(labs[i],lab);rr.append(i);vv.append(vec)
 for j in range(0,len(rr),500):
  v=np.array(vv[j:j+500],dtype='float64')/1e5;a,b=v[:,:,0],v[:,:,1];de=a[:,d.j]*b[:,d.k]-a[:,d.k]*b[:,d.j]
  G,B=planes(d.rr[rr[j:j+500]],de);rows.append(G);bs.append(B)
 print('initial phase planes',len(rr),flush=True)
phase_import()
def matrices(p):
 edges=np.r_[x,0][lookup]+fac;H=np.zeros((len(p),56,56),dtype=complex);H[:,d.j,d.k]=.5j*edges[p];return H+H.conj().swapaxes(1,2)
def raw(ix,want=False):
 H=matrices(d.rr[ix]);iv=1/np.sqrt(d0[ix]);H*=iv[:,:,None]*iv[:,None,:]
 if want:return np.linalg.eigh(H)[1][:,:,0]*iv
 return -np.linalg.eigvalsh(H)[:,0]
src=(base/'quickfit.py').read_text();exec(src[src.index('def optimal('):src.index('def assess(')])
par=clarabel.DefaultSettings();par.verbose=False;par.max_threads=1;par.tol_feas=2e-9;par.tol_gap_abs=1e-8
best=const+ob@v0;bx=v0.copy();active=np.arange(nall);allrow=np.arange(nall)
for it in range(100):
 full=it%6==0
 rs=allrow if full else active
 cs=np.concatenate([raw(chunk) for chunk in np.array_split(rs,1+len(rs)//360)]);order=np.argsort(cs)
 sel=order[-min(75,len(order)):];high=order[cs[order]>max(.99935,cs.max()-.002)]
 rd=np.setdiff1d(high,sel);sel=np.r_[sel,rng.choice(rd,min(45,len(rd)),False)];ix=rs[sel]
 for idxs in np.array_split(np.arange(len(ix)),1+len(ix)//36):
  t=ix[idxs];H=matrices(d.rr[t]);dd,pr=optimal(d,H,d0[t]*cs[sel[idxs],None]);ns=dd.sum(1);yes=ns<cs[sel[idxs]]
  cs[sel[idxs[yes]]]=ns[yes];d0[t[yes]]=dd[yes]/ns[yes,None];A,b=planes(d.rr[t],pr);rows.append(A);bs.append(b)
 if full:
  o=np.argsort(cs);active=np.unique(np.r_[o[-650:],rng.choice(o[-4800:-650],450,False)]);w=max(1.,cs.max());action=(const+ob@x)/w
  if action>best:
   best=action;bx=x.copy();y=x0.copy();y[-nv:]=x
   np.savez(r/'best.npz',x=y/w,area=best,d0=seed['d0'],d1=seed['d1'],d2=d0)
 print(it,full,best,const+ob@x,cs.max(),time.monotonic()-st,flush=True)
 A=sparse.csc_matrix(np.vstack(rows));b=np.concatenate(bs);rad=.0015 if it<16 else .003
 lo=bx-rad;hi=bx+rad;A=sparse.vstack([A,sparse.eye(nv),-sparse.eye(nv)],format='csc');b=np.r_[b,hi,-lo];pen=25
 P=sparse.diags(np.full(nv,pen),format='csc');q=-ob-pen*bx;sv=clarabel.DefaultSolver(P,q,A,b,[clarabel.NonnegativeConeT(len(b))],par);sol=sv.solve()
 nvx=np.array(sol.x)
 if it%6==4:x=.40*bx+.60*nvx
 else:x=.10*bx+.90*nvx
