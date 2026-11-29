"""Export exactly one added ring coefficient and the matrices it changes."""
from pathlib import Path
import ctypes,json,sys,time,shutil
import numpy as np
from fractions import Fraction
P=Path(__file__).resolve().parent;ref=P.parent/'widefine';B=P.parent/'bulk';tag,delta_str,out_s=sys.argv[1:];out=Path(out_s);out.mkdir(exist_ok=True);S=np.load('extend25-seed.npz');former=P.parent/f'joint/m4/cert{tag}';src=ref;z=np.load(ref/'extend25.npz');born=z['born'][35];key=tuple(np.load(B/'fine1.npz')['keys'][born]);cc=0
lib=ctypes.CDLL(str((P.parents[1]/'opt26/fuse/oriented/libfastcheck.so').resolve())).verify_hermitian;ptr=ctypes.POINTER(ctypes.c_int64);lib.argtypes=[ctypes.c_int,ptr,ptr];delta=Fraction(delta_str);T0=time.monotonic()
for l in (1,2):
 c=json.loads((former/f'bulk-L{l}.json').read_text());T=c['T'];p=np.array(c['p']);D=np.load(B/f'fine{l}.npz');n=int(D['n']);g=D['grid'];R=np.load('rr25.npy',mmap_mode='r') if l==1 else D['rr'];d=np.load('d25.npy',mmap_mode='r') if l==1 else S['d2'];m=np.zeros(len(p),bool);m[born]=1 if l==1 else 0
 if l==2:m=z['fmap']==35
 step=delta*T/(1 if l==1 else 2);assert step.denominator==1;p[m]+=int(step);ix=np.flatnonzero(m);wi=np.array(D['weight']);val=Fraction(sum(int(a)*int(b) for a,b in zip(wi,p)),128*n*n*T);j,k=np.triu_indices(n,1);ROWS=[];IDS=[];aa=[]
 for st in range(0,len(R),450):
  w=R[st:st+450];active=np.flatnonzero(m[w].any(1))
  if not len(active):continue
  r=w[active];iv=1/np.sqrt(d[st+active]);H=np.zeros((len(r),n,n),complex);H[:,j,k]=.5j*p[r]*iv[:,j]*iv[:,k]/T;H+=H.conj().swapaxes(1,2);norm=-np.linalg.eigvalsh(H)[:,0];aa.extend(norm);u=np.ceil(d[st+active]*(np.minimum(1-1e-10,norm+.6*np.maximum(0,1-norm)))[:,None]*T).astype(np.int64)
  assert np.max(norm)<1-2e-10 and u.sum(1).max()<=T,(n,st,int(u.sum(1).max()),max(norm))
  e=np.ascontiguousarray(p[r]);dd=np.ascontiguousarray(2*u)
  for b,h in zip(e,dd):assert lib(n,b.ctypes.data_as(ptr),h.ctypes.data_as(ptr))
  ROWS.append(u);IDS.extend(st+active)
 print('verified',n,len(IDS),'max active spectral',max(aa),'rho',val,float(val)*np.pi**2,'elapsed',time.monotonic()-T0,flush=True)
 np.savez_compressed(out/f'one-L{l}.npz',row=np.array(IDS,dtype=np.int32),d=np.vstack(ROWS));(out/f'one-L{l}.json').write_text(json.dumps(dict(n=n,T=T,grid=g.tolist(),key28=list(map(int,key)),delta=str(delta),rho=str(val),changed=ix.tolist(),band_ticks=20 if l==1 else 16),indent=2)+'\n')
