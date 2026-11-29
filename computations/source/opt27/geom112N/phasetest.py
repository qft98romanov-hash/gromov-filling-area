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

base=np.load(r.parent/'geom112F'/'prepared112-1.npz')['p'];end=np.load(r.parent/'geom112F'/'frozen-best.npz')['p'];delta=(end-base)[rows];target=6.100002;x=delta*((target-core)/(delta@gain));np.save(r/'candidate.npy',x)
w=ww.copy();w[inds]+=x;ws=w[ids];fused=np.zeros((M,112,2),int);fused[:,:,0]=100000;hi=np.zeros(M);pool=[]
for rep in range(15):
 first=optimize(fused,w,14,8329+rep);pool.append(first);v=np.concatenate(pool[-4:]);e=edges(v);score=e@ws.T;ii=score.argmax(0);ini=v[ii];second=optimize(ini,w,4,3243+rep);q=edges(second)@ws.T;idx=q.argmax(0);sel=second[idx];val=q[idx,np.arange(M)];better=val>hi;hi=np.maximum(hi,val);fused[better]=sel[better];np.save(r/'adversarial.npy',fused);print(rep,target,'max',hi.max(),'rows',np.argsort(hi)[-4:],'p95',np.quantile(hi,.95),flush=True)
