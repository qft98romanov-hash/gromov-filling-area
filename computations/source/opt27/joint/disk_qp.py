import os,time,sys,json,ctypes
import numpy as np
from scipy.sparse import csr_matrix,vstack,diags
from pathlib import Path
from types import SimpleNamespace
here=Path(__file__).resolve().parent;root=here.parents[1]/'opt26'/'fuse';sys.path.insert(0,str(root.parent/'rank'/'deps'));import clarabel
nv=312; start=time.monotonic(); ds=[]
seed=np.load(here/'qp.npz');bestx=seed['x'].copy();best=seed['area'];x=bestx.copy()
lib=ctypes.CDLL(str(root/'angles.so')).angles
ip=lambda x:x.ctypes.data_as(ctypes.c_void_p)
lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p]
for i in range(3):
 f=np.load(root/f'data{i}.npz');d=SimpleNamespace(**dict(f));d.level=i;d.n=int(d.n);d.m=len(d.rr);d.ids[d.ids<0]=nv;d.mu=np.where(d.den,1./np.maximum(1,d.den),0);d.mus=d.mu[d.rr];d.cols=d.ids[d.rr];d.j,d.k=np.triu_indices(d.n,1);d.init=np.zeros((d.m,d.n,2),dtype=float);d.diag=seed[f'd{i}'];ds.append(d)
d=ds[-1];o=np.zeros(nv+1);np.add.at(o,d.ids,d.mu*d.weight);obj=o[:-1]*np.pi**2/(128*d.n**2)
def convert(d,ix,db):
 a=np.zeros((len(ix),nv+1));np.add.at(a,(np.arange(len(ix))[:,None],d.cols[ix]),db*d.mus[ix]);return a[:,:-1]
cuts=[]
for path in [root/'deliverable/upper312.json',root/'dual2_bound.json',root/'dual3_bound.json',here/'dual_bound.json']:
 for lev,ix,v,y in json.loads(path.read_text())['rows']:
  d=ds[lev];v=np.asarray(v)/1e5;dif=v[d.j,0]*v[d.k,1]-v[d.j,1]*v[d.k,0];cuts.append(csr_matrix(convert(d,[ix],dif[None,:])))
params=clarabel.DefaultSettings();params.verbose=False;params.max_threads=1;params.tol_feas=1e-8;params.tol_gap_abs=1e-8;params.tol_gap_rel=1e-8
PEN=float(os.getenv('PEN','10'))
for it in range(100):
 mx=0
 for d in ds:
  w=np.r_[x,0][d.ids]*d.mu
  if it==0:
   H=np.zeros((d.m,d.n,d.n),dtype=complex);H[:,d.j,d.k]=1j*w[d.rr]/2;H+=H.conj().transpose(0,2,1);ii=np.arange(d.n);H[:,ii,ii]=d.diag;v,U=np.linalg.eigh(H);d.init=np.ascontiguousarray(U[:,:,0]).view('float64').reshape(d.m,d.n,2)
  out=np.zeros((d.m,d.n,2),dtype='int32');lib(d.m,d.n,ip(d.rr),ip(w),ip(d.init),4 if it%5 else 8,100,88771+it,ip(out));d.init=out.astype(float);xx=d.init[:,:,0]/1e5;yy=d.init[:,:,1]/1e5;diff=xx[:,d.j]*yy[:,d.k]-yy[:,d.j]*xx[:,d.k];value=np.sum(w[d.rr]*diff,axis=1);mx=max(mx,value.max());ix=np.flatnonzero(value>(.998 if it==0 else .99996))
  if len(ix): cuts.append(csr_matrix(convert(d,ix,diff[ix])))
 val=obj@x/mx
 if val>best:
  best=val;bestx=x/mx;np.savez(here/'disk.npz',x=bestx,area=best)
 print(it,'best',best,'curr',val,'mx',mx,'time',time.monotonic()-start,flush=True)
 A=vstack(cuts,format='csc');q=-obj-PEN*bestx
 st=clarabel.DefaultSolver(diags([PEN]*nv,format='csc'),q,A,np.ones(A.shape[0]),[clarabel.NonnegativeConeT(A.shape[0])],params);sol=st.solve();v=np.asarray(sol.x)
 if it%4==3:
  y=np.asarray(sol.z);ii=np.where(y>1e-7)[0];cuts=[A[ii].tocsr()]
 x=.7*v+.3*bestx if it%5!=3 else .30*v+.70*bestx
 if it in (20,45,70):PEN*=.7
