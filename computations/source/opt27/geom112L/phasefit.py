from pathlib import Path
import sys,ctypes,time,numpy as np
r=Path(__file__).resolve().parent;z=np.load(r/'data112.npz');s=np.load(r/'prepared112-1.npz');rr=z['rr'];n=112;sel,inv=np.unique(rr.ravel(),return_inverse=True);ids=np.ascontiguousarray(inv.reshape(rr.shape),dtype='int16');w=np.ascontiguousarray(s['p'][sel]);n=len(rr);lib=ctypes.CDLL(str(r.parent.parent/'opt26'/'fuse'/'angles.so')).angles;ip=lambda v:v.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];a,b=np.triu_indices(112,1)
rng=np.random.default_rng(120);M=rr.shape[0];rows=z['free'];inds=np.searchsorted(sel,rows);assert(np.all(sel[inds]==rows))

import json
from scipy import sparse
sys.path.insert(0,str(r.parent.parent/'opt26'/'rank'/'deps'));import clarabel
op=clarabel.DefaultSettings();op.verbose=False;op.max_threads=1;op.tol_gap_abs=1e-10
slt=np.full(len(w),len(rows),int);slt[inds]=np.arange(len(rows));rrid=slt[ids];gain=z['w'][rows]*np.pi**2/(128*112**2);core=z['w']@s['p']*np.pi**2/(128*112**2);ww=w.copy();x=np.zeros(len(rows));best=core;cen=x.copy();cc=[];bb=[];rng=np.random.default_rng(458);first=time.monotonic()
for it in range(92):
 w=ww.copy();w[inds]+=x;w=np.ascontiguousarray(w);val=np.zeros(M);herow=None
 for rep in range(2 if it%8==0 else 1):
  ar=np.zeros((M,112,2),'int32');lib(M,112,ip(ids),ip(w),None,10 if rep else 6,80,491+3*it+rep,ip(ar))
  for cx,sx in ((1,0),(0,1),(-1,0),(0,-1)):
   v=ar.astype(np.int64);i0=ar[:,1::2,0];i1=ar[:,1::2,1];v[:,1::2,0]=cx*i0-sx*i1;v[:,1::2,1]=sx*i0+cx*i1
   e=(v[:,a,0]*v[:,b,1]-v[:,a,1]*v[:,b,0])/1e10;raw=np.sum(e*w[ids],axis=1);basev=e@np.zeros(e.shape[1]);jac=np.stack([np.bincount(t,weights=k,minlength=len(rows)+1)[:-1] for t,k in zip(rrid,e)]);val=np.maximum(val,raw);keep=(raw>.960) if it>2 else np.ones(M,bool);cc.extend(jac[keep]);bb.extend(1-raw[keep]+jac[keep]@x)
 ratio=(core+gain@x)/max(1,val.max())
 if ratio>best:
  best=ratio;cen=x.copy();np.savez(r/'phase-best.npz',x=x,empirical=best,mx=val.max())
 A=sparse.csc_matrix(np.stack(cc));rhs=np.array(bb);pen=190. if it<15 else 105. if it<45 else 58.; P=sparse.eye(len(rows),format='csc')*pen;sv=clarabel.DefaultSolver(P,-gain-pen*cen,A,rhs,[clarabel.NonnegativeConeT(len(rhs))],op);so=sv.solve();v=np.array(so.x);x=cen+.7*(v-cen)
 if it%6==5:
  keep=(np.array(so.z)>1e-8)|(rhs-A@v<.00002);cc=list(A[keep].toarray());bb=list(rhs[keep])
 print(it,'sampled phase only',best,'raw',core+gain@x,'current max phase',val.max(),'sec',round(time.monotonic()-first,1),flush=True)
