"""Optimize weights, with per-cell diagonals responding affinely to weight changes."""
from pathlib import Path
import numpy as np,sys,time
from types import SimpleNamespace
from scipy.optimize._highspy._core import _Highs
from scipy.sparse import csr_matrix
st=time.monotonic();typ,source,tag=sys.argv[1:4];ip=np.load(source);seed=ip['x'];nv=len(seed);seedx=np.r_[seed,0];D=[];slope=.85;rounds=int(sys.argv[4]) if len(sys.argv)>4 else 100
for l in range(3):
 q=SimpleNamespace(**dict(np.load(f'{typ}{l}.npz')));q.n=int(q.n);q.j,q.k=np.triu_indices(q.n,1);q.id=q.ids[q.rr].astype('int16');q.d=ip[f'd{l}'];q.f=(1./np.maximum(q.den[q.rr],1));q.f[q.id<0]=0;q.id[q.id<0]=nv;q.M=len(q.rr);q.adj=[]
 for i in range(q.n): q.adj.append(np.flatnonzero((q.j==i)|(q.k==i)))
 q.inc=np.zeros((len(q.j),q.n));q.inc[np.arange(len(q.j)),q.j]=.5;q.inc[np.arange(len(q.j)),q.k]=.5
 q.ph=np.empty(q.id.shape,'float32');q.use=np.arange(q.M)
 for j in range(0,q.M,400):
  sl=slice(j,j+400);iv=1/np.sqrt(q.d[sl]);w=q.f[sl]*seedx[q.id[sl]]*(iv[:,q.j]*iv[:,q.k]);H=np.zeros((len(w),q.n,q.n),dtype=complex);H[:,q.j,q.k]=.5j*w;H+=H.conj().swapaxes(1,2);va,V=np.linalg.eigh(H);z=V[:,:,0];z/=np.maximum(abs(z),1e-12);q.ph[sl]=(z[:,q.j].conj()*z[:,q.k]).imag*q.f[sl]*slope
 D.append(q)
O=np.bincount(D[-1].ids+1,D[-1].weight/np.maximum(D[-1].den,1),minlength=nv+1)[1:]*np.pi**2/(128*56**2)
obj=O;lp=_Highs();idx=np.arange(nv,dtype=np.int32);lim=.000055
for k,v in [('threads',1),('log_to_console',False),('presolve','off'),('dual_feasibility_tolerance',1e-8),('primal_feasibility_tolerance',1e-9)]:lp.setOptionValue(k,v)
lp.addVars(nv,seed-lim,seed+lim);lp.changeColsCost(nv,idx,-obj)
def diag(q,x,ix):
 if isinstance(ix,slice): sl=ix
 else: sl=ix
 a=q.ph[sl]*(x[q.id[sl]]-seedx[q.id[sl]]);return q.d[sl]*(1-a.sum(1)[:,None])+a@q.inc

def evaluate(q,x,ix,vec=False):
 d=diag(q,x,ix);iv=1/np.sqrt(np.maximum(d,1e-12));w=q.f[ix]*x[q.id[ix]]*(iv[:,q.j]*iv[:,q.k]);H=np.zeros((len(w),q.n,q.n),dtype=complex);H[:,q.j,q.k]=.5j*w;H+=H.conj().swapaxes(1,2)
 if vec:
  val,V=np.linalg.eigh(H);return -val[:,0],V[:,:,0]*iv
 return -np.linalg.eigvalsh(H)[:,0]

def addcut(q,ix,v):
 edge=(v[:,q.j].conj()*v[:,q.k]).imag*q.f[ix];w=abs(v)**2;mean=(w*q.d[ix]).sum(1);adj=q.ph[ix]*(.5*(w[:,q.j]+w[:,q.k])-mean[:,None]);rhs=mean-(adj*seedx[q.id[ix]]).sum(1);rows=np.zeros((len(ix),nv+1));np.add.at(rows,(np.arange(len(ix))[:,None],q.id[ix]),edge-adj);A=csr_matrix(rows[:,:-1]);l=len(rows);lp.addRows(l,np.full(l,-np.inf),rhs,A.nnz,A.indptr,A.indices,A.data)
for l,q in enumerate(D):
 path=Path(f'cut-{typ}-{l}.npz');
 if path.exists():
  t=np.load(path);rows=t['row'];vec=t['vec'];
  for j in range(0,len(rows),500):addcut(q,rows[j:j+500],vec[j:j+500]);
print('prep',round(time.monotonic()-st,1),flush=True)
xc=seed.copy();bestx=xc.copy();best=0;U=0
for it in range(rounds):
 x=np.r_[xc,0];full=(it%14==0 or it<=1);worst=0
 for q in D:
  ix=np.arange(q.M) if full else q.use;n=np.concatenate([evaluate(q,x,ix[j:j+500]) for j in range(0,len(ix),500)]);worst=max(worst,n.max());
  if full:q.use=np.unique(np.r_[np.flatnonzero(n>.99960),np.argsort(n)[-70:]])
  bad=np.flatnonzero(n>(.9997 if it==0 else 1.000000004));
  if len(bad)>240: order=np.argsort(n[bad]);bad=bad[np.r_[order[-160:],order[:-160:max(1,(len(order)-160)//80)]]]
  if len(bad):v=evaluate(q,x,ix[bad],True)[1];addcut(q,ix[bad],v);U+=len(bad)
 if full or obj@xc/worst>best+1e-6:
  if not full:
   for q in D:
    skip=np.setdiff1d(np.arange(q.M),q.use,assume_unique=True);new=[]
    for j in range(0,len(skip),600):
     ix=skip[j:j+600];v=evaluate(q,x,ix);worst=max(worst,v.max());new.extend(ix[v>.9998].tolist())
    if new:q.use=np.unique(np.r_[q.use,new]).astype(int)
  if obj@xc/worst>best:
   best=obj@xc/worst;bestx=xc/worst;out={f'd{l}':np.concatenate([diag(q,x,slice(j,j+500)) for j in range(0,q.M,500)]) for l,q in enumerate(D)};np.savez(tag+'-best.npz',area=best,x=bestx,**out)
 print(it,round(best,9),round(obj@xc,9),round(worst,7),U,round(time.monotonic()-st,1),flush=True)
 if it in (8,17,30,44,59,80):lim=min(.0008,lim*1.5);lp.changeColsBounds(nv,idx,bestx-lim,bestx+lim)
 lp.run();xp=np.array(lp.getSolution().col_value);blend=.35 if it%4==0 else .7 if it%5==0 else .93;xc=bestx+blend*(xp-bestx)
