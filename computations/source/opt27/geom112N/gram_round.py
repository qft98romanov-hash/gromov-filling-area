from pathlib import Path
import math,sys,ctypes,time,numpy as np
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r.parent.parent/'opt26'/'cap'));from conditional import certify_numerically
q=np.load(r/'data112.npz');rr=q['rr'];p=np.load(r/'prepared112-1.npz')['p'];p[q['free']]+=np.load(r/'candidate.npy');iu,iv=np.triu_indices(112,1)
lib=ctypes.CDLL(str(r.parent.parent/'opt26'/'fuse'/'angles.so')).angles;ip=lambda t:t.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];lib.restype=None
rng=np.random.default_rng(4589);un=np.ascontiguousarray(np.arange(6216),dtype='int16');start=time.monotonic()
def round_one(i,cs):
 w=np.ascontiguousarray(p[rr[i]]);B=np.zeros((112,112));B[iu,iv]=w;B-=B.T.copy();sv,v,G=certify_numerically(B,cs,max_mu=1e-8,stop=-1)
 ss,V=np.linalg.eigh(G);keep=ss>2e-3;zz=V[:,keep]*np.sqrt(ss[keep]);m=zz.shape[1];a=rng.standard_normal((m,6000))+1j*rng.standard_normal((m,6000));Z=zz@a;Z/=np.maximum(abs(Z),1e-60);v=np.sum(Z.real*(B@Z.imag),axis=0);h=np.argsort(abs(v))[-40:];Z=Z[:,h].T.copy();Z[v[h]<0]=Z[v[h]<0].conj();init=np.ascontiguousarray(np.stack([Z.real,Z.imag],axis=-1));M=len(init);ids=np.ascontiguousarray(np.tile(un,(M,1)));ans=np.zeros((M,112,2),'int32');lib(M,112,ip(ids),ip(w),ip(init),1,320,1,ip(ans));a=ans.astype(np.int64);e=(a[:,iu,0]*a[:,iv,1]-a[:,iu,1]*a[:,iv,0])/1e10;val=e@w;high=val.max();np.savez(r/f'gram-row-{i}.npz',row=i,angles=ans[val.argmax()],w=w,max=high);print(i,cs,'rank',m,'SDP',sv,'round',high,'sec',round(time.monotonic()-start,1),flush=True)
 if high>1:print('FAILED target',flush=True);sys.exit(1)
for i in [0,1,22,23,40,41,14,36,48,52,4,18,32]:round_one(i,[])
