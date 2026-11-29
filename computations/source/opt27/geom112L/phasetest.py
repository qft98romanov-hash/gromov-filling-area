from pathlib import Path
import sys,ctypes,time,numpy as np
r=Path(__file__).resolve().parent;z=np.load(r/'data112.npz');s=np.load(r/'prepared112-1.npz');rr=z['rr'];n=112;sel,inv=np.unique(rr.ravel(),return_inverse=True);ids=np.ascontiguousarray(inv.reshape(rr.shape),dtype='int16');w=np.ascontiguousarray(s['p'][sel]);n=len(rr);lib=ctypes.CDLL(str(r.parent.parent/'opt26'/'fuse'/'angles.so')).angles;ip=lambda v:v.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];a,b=np.triu_indices(112,1)
rng=np.random.default_rng(120);M=rr.shape[0];rows=z['free'];inds=np.searchsorted(sel,rows);assert(np.all(sel[inds]==rows))
mins=np.zeros(M);S=10**10
for it in range(4):
 arr=np.zeros((M,112,2),'int32');lib(M,112,ip(ids),ip(w),None,8,65,122+it,ip(arr));v=arr.astype(np.int64);e=(v[:,a,0]*v[:,b,1]-v[:,a,1]*v[:,b,0])/S;score=np.sum(e*w[ids],axis=1);mins=np.maximum(mins,score);print(it,len(sel),np.quantile(mins,[0,.5,.95,1]),flush=True)
