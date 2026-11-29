from pathlib import Path
import sys,ctypes,time,numpy as np
r=Path(__file__).resolve().parent;z=np.load(r/'data112.npz');s=np.load(r/'prepared112-1.npz');rr=z['rr'];n=112;sel,inv=np.unique(rr.ravel(),return_inverse=True);ids=np.ascontiguousarray(inv.reshape(rr.shape),dtype='int16');w=np.ascontiguousarray(s['p'][sel]);n=len(rr);lib=ctypes.CDLL(str(r.parent.parent/'opt26'/'fuse'/'angles.so')).angles;ip=lambda v:v.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];a,b=np.triu_indices(112,1)
rng=np.random.default_rng(120);M=rr.shape[0];rows=z['free'];inds=np.searchsorted(sel,rows);assert(np.all(sel[inds]==rows))

basew=w.copy();z0=np.load(r.parent/'geom112F'/'prepared112-1.npz')['p'];zt=np.load(r.parent/'geom112F'/'frozen-best.npz')['p'];delta=zt[sel]-z0[sel];base=z['w']@s['p']*np.pi**2/(128*112**2);gain=z['w']@(zt-z0)*np.pi**2/(128*112**2)
for factor in [1,2,3,4,6,8,10,15]:
 w=np.ascontiguousarray(basew+factor*delta);hi=np.zeros(M)
 for it in range(2):
  arr=np.zeros((M,112,2),'int32');lib(M,112,ip(ids),ip(w),None,12,105,8742+it,ip(arr));v=arr.astype(np.int64);e=(v[:,a,0]*v[:,b,1]-v[:,a,1]*v[:,b,0])/1e10;hi=np.maximum(hi,(e*w[ids]).sum(1))
 print(factor,'raw',base+factor*gain,'tested phase norm',hi.max(),'95%',np.quantile(hi,.95),flush=True)
