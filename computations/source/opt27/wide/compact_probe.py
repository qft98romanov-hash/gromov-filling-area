"""Check where existing parent witnesses can be reused without supplemental files."""
from pathlib import Path
import numpy as np,ctypes,json
P=Path(__file__).resolve().parent;B=P.parent/'bulk';S=np.load('extend25-seed.npz');tag='E';T=10**14;u=np.load('d25.npy',mmap_mode='r');z=np.load(P.parent/'widefine'/'extend25.npz');q=P.parent/'joint/m4/certE';root=P.parents[1]/'opt26/fuse/oriented';lib=ctypes.CDLL(str(root/'libfastcheck.so')).verify_hermitian;ptr=ctypes.POINTER(ctypes.c_int64);lib.argtypes=[ctypes.c_int,ptr,ptr]
for l in (1,2):
 spec=json.loads((q/f'bulk-L{l}.json').read_text());p=np.array(spec['p']);f=np.load(B/f'fine{l}.npz');n=int(f['n']);s=np.load(f'one-certified/one-L{l}.npz');row=s['row'];rr=np.load('rr25.npy',mmap_mode='r') if l==1 else f['rr'];m=np.zeros(len(p),bool)
 if l==1:m[z['born'][35]]=1
 else:m=z['fmap']==35
 p[m]+=T//(25000*(1 if l==1 else 2));d=np.copy(u[row]) if l==1 else S['d2'][row]; 
 if l==1:
  new=row>=len(f['rr'])
  for parity in [0,1]:
   block=d[new,parity::2];d[new,parity::2]=.5*block/block.sum(1)[:,None]
 bad=[]
 for st in range(0,len(row),300):
  rs=row[st:st+300];D=np.floor(d[st:st+len(rs)]*(1-1e-8)*T).astype('int64');W=np.ascontiguousarray(p[rr[rs]]);D=np.ascontiguousarray(D*2)
  for r,w,h in zip(rs,W,D):
   if not lib(n,w.ctypes.data_as(ptr),h.ctypes.data_as(ptr)):bad.append(r)
 print(n,len(row),'exceptions',len(bad),bad[:12],flush=True);np.save(f'one-certified/probe-bad{l}.npy',bad)
