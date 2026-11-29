"""Build rational width-5/2 calibration at level 28 and test every explicit matrix."""
from pathlib import Path
from fractions import Fraction
import sys,time
import numpy as np
import json
P=Path('../bulk'); base=np.load('extend25-seed.npz'); old=np.load('extend25.npz'); test=np.load(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
from ctypes import CDLL,c_int,c_int64,POINTER
R=Path('../../opt26/fuse/oriented');speed=CDLL(str(R.resolve()/'libfastcheck.so')).verify_hermitian;ptr=POINTER(c_int64);speed.argtypes=[c_int,ptr,ptr]
T=10**14;v=np.r_[np.rint(base['x']*T/4).astype('int64')*4,0];pert=np.r_[np.rint(test['inc']*T/2).astype('int64')*2,0];cap=0;fix=[];t=time.monotonic()
for l in range(3):
 f=np.load(P/f'fine{l}.npz');n=int(f['n']);p=np.where(f['den']>0,v[f['ids']]//np.maximum(f['den'],1),0);p0=p.copy();rr=np.load('rr25.npy',mmap_mode='r') if l==1 else f['rr'];d0=np.load('d25.npy',mmap_mode='r') if l==1 else base[f'd{l}'];d=test[f'd{l}'] if l else d0;j,k=np.triu_indices(n,1);frac=Fraction(sum(int(a)*int(b) for a,b in zip(p,f['weight'])),128*n*n)
 if l==1:p[old['born']]+=pert[:-1]
 if l==2:p+=pert[old['fmap']]//2
 delta=p-p0;rows=np.empty((len(rr),n),np.int64);diff=0
 for st in range(0,len(rr),280):
  r=rr[st:st+280];ee=p[r];D=d[st:st+len(r)];iroot=1/np.sqrt(D);H=np.zeros((len(r),n,n),complex);H[:,j,k]=.5j*iroot[:,j]*iroot[:,k]*ee/T;H+=H.conj().swapaxes(1,2);norm=-np.linalg.eigvalsh(H)[:,0];dg=D*norm[:,None]
  if l:
   # The old diagonal, plus a diagonally dominant compensation for every changed edge.
   Dold=d0[st:st+len(r)];iroot=1/np.sqrt(Dold);H[:,j,k]=.5j*iroot[:,j]*iroot[:,k]*p0[r]/T;H[:,k,j]=-H[:,j,k];norm0=-np.linalg.eigvalsh(H)[:,0];alt=Dold*norm0[:,None];aa=.5*np.abs(delta[r])/T
   for q in range(n):
    alt[:,q]+=aa[:,(j==q)|(k==q)].sum(1)
   good=alt.sum(1)<dg.sum(1);dg[good]=alt[good];diff+=good.sum()
  z=np.ceil((dg*(1+1.5e-8)+1.1e-12)*T).astype(np.int64);rows[st:st+len(r)]=z;diag=np.ascontiguousarray(2*z);edges=np.ascontiguousarray(ee,dtype='int64');
  for ix in range(len(r)):
   if not speed(n,edges[ix].ctypes.data_as(ptr),diag[ix].ctypes.data_as(ptr)):raise RuntimeError((l,st+ix))
  if st%28000==0:print('row',n,st,len(rr),round(time.monotonic()-t,1),flush=True)
 cap=max(T,cap,int(rows.sum(1).max()));fix.append((p,rows,f['grid'].tolist(),f['weight'],n));print('tested',n,len(rows),cap,diff,flush=True)
for l,(p,rows,g,w,n) in enumerate(fix):
 rho=Fraction(sum(int(a)*int(b) for a,b in zip(p,w)),128*n*n*cap);np.savez_compressed(out/f'width-level{l}.npz',p=p,rows=rows)
 rec=dict(level=l,n=n,T=cap,grid=g,rho=str(rho),band_ticks=(0,20,16)[l],label_order='canonical recursion')
 (out/f'width-level{l}.json').write_text(json.dumps(rec,indent=2)+'\n');print(n,rho,float(rho)*np.pi**2,flush=True)
