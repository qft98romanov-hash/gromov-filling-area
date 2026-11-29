from pathlib import Path
import sys,ctypes,time,numpy as np
r=Path(__file__).resolve().parent;z=np.load(r/'data112.npz');s=np.load(r/'prepared112-1.npz');rr=z['rr'];n=112;sel,inv=np.unique(rr.ravel(),return_inverse=True);ids=np.ascontiguousarray(inv.reshape(rr.shape),dtype='int16');w=np.ascontiguousarray(s['p'][sel]);n=len(rr);lib=ctypes.CDLL(str(r.parent.parent/'opt26'/'fuse'/'angles.so')).angles;ip=lambda v:v.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];a,b=np.triu_indices(112,1)
rng=np.random.default_rng(120);M=rr.shape[0];rows=z['free'];inds=np.searchsorted(sel,rows);assert(np.all(sel[inds]==rows))

import json
from scipy import sparse
sys.path.insert(0,str(r.parent.parent/'opt26'/'rank'/'deps'));import clarabel
op=clarabel.DefaultSettings();op.verbose=False;op.max_threads=1;op.tol_gap_abs=1e-10
slt=np.full(len(w),len(rows),int);slt[inds]=np.arange(len(rows));rrid=slt[ids];gain=z['w'][rows]*np.pi**2/(128*112**2);core=z['w']@s['p']*np.pi**2/(128*112**2);ww=w.copy();x=np.zeros(len(rows));best=core;cen=x.copy();cc=[];bb=[];rng=np.random.default_rng(458);first=time.monotonic()

def edges(v):
 q=v.astype(np.int64);return (q[:,a,0]*q[:,b,1]-q[:,a,1]*q[:,b,0])/1e10
def optimize(start,ww,tries,seed):
 out=np.zeros((M,112,2),'int32');init=np.ascontiguousarray(start,dtype=float) if start is not None else None
 lib(M,112,ip(ids),ip(np.ascontiguousarray(ww)),ip(init) if init is not None else None,tries,110,seed,ip(out));return out
seed=np.zeros((M,112,2),int);seed[:,:,0]=100000;pool=[]
for it in range(62):
 w=ww.copy();w[inds]+=x;matw=w[ids]
 if it==0:x0=np.load(r/'phase-validated-x.npy')
 curr=optimize(seed,w,8,3493+it);fixtures=[curr]+pool[-6:];vals=np.vstack([f for f in fixtures]);es=edges(vals);top=(es@matw.T).argmax(0);ini=vals[top];strong=optimize(ini,w,4,9616+it)
 fixed=[strong,ini,curr]
 if it%3==0:pool.append(strong.copy())
 val=np.full(M,-np.inf)
 for f in fixed:
  for cx,sx in ((1,0),(0,1),(-1,0),(0,-1)):
   v=f.copy();i0=f[:,1::2,0];i1=f[:,1::2,1];v[:,1::2,0]=cx*i0-sx*i1;v[:,1::2,1]=sx*i0+cx*i1;e=edges(v);score=e@matw.T
   for idx in range(M):
    ids_use=np.argsort(score[:,idx])[-3:];vv=score[ids_use,idx];ix=ids_use[np.argmax(vv)]
    if vv.max()>val[idx]:val[idx]=vv.max();seed[idx]=v[ix]
    for lz in ids_use:
     if score[lz,idx]>.98 or it<2:
      ae=np.bincount(rrid[idx],weights=e[lz],minlength=len(rows)+1)[:-1];cc.append(ae);bb.append(.99965-score[lz,idx]+ae@x)
 ratio=(core+gain@x)/max(1,val.max())
 if ratio>best:
  best=ratio;cen=x.copy();np.savez(r/'phase-strong.npz',x=x,empirical=best,mx=val.max(),seed=seed)
 A=sparse.csc_matrix(np.stack(cc));rhs=np.array(bb);pen=260. if it<15 else 150. if it<38 else 70.;P=sparse.eye(len(rows),format='csc')*pen;sv=clarabel.DefaultSolver(P,-gain-pen*cen,A,rhs,[clarabel.NonnegativeConeT(len(rhs))],op);so=sv.solve();v=np.array(so.x);x=cen+.7*(v-cen)
 if it==0:x=x0
 if it%4==3:
  keep=(np.array(so.z)>1e-9)|(rhs-A@v<.00015);cc=list(A[keep].toarray());bb=list(rhs[keep])
 print(it,'transferred phase only',best,'next',core+gain@x,'current max phase',val.max(),'sec',round(time.monotonic()-first,1),flush=True)
