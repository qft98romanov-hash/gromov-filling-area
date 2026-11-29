"""Three-level optimization on Tang's full grids; cutting planes for disk SDP relaxation."""
from pathlib import Path
from types import SimpleNamespace
from scipy import sparse
import json,sys,time,os
import numpy as np
from scipy.optimize._highspy._core import _Highs
r=Path(__file__).resolve().parent; src=r; orig=r.parents[2]/'opt26'; sys.path.insert(0,str(orig/'rank'/'deps')); import clarabel
start=time.monotonic();rng=np.random.default_rng(88)
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from shutil import copyfileobj
mem=TemporaryDirectory();cache=Path(mem.name);seedfile=Path(sys.argv[1]);D=[];nv=0
for l in range(3):
 f=np.load(src/f'twenty{l}.npz');
 with ZipFile(src/f'twenty{l}.npz') as z:
  name=src/f'rows{l}.npy'
  if not name.exists():
   with z.open('rr.npy') as u, name.open('wb') as v:copyfileobj(u,v,1024*1024)
 with ZipFile(seedfile) as z:
  path=cache/f'd{l}.npy'
  with z.open(f'd{l}.npy') as u,path.open('wb') as v:copyfileobj(u,v,1024*1024)
 d=SimpleNamespace(l=l,n=int(f['n']),rr=np.load(name,mmap_mode='r'),ids=f['ids'],den=f['den'],wg=f['weight'],d=np.load(path,mmap_mode='r+'),grid=f['grid']);d.m=len(d.rr);d.j,d.k=np.triu_indices(d.n,1);d.active=np.arange(0,d.m,max(1,d.m//500));d.mult=np.where(d.den,1/np.maximum(d.den,1),0);nv=max(nv,d.ids.max()+1);D.append(d)
for d in D:d.ids[d.ids<0]=nv
x=np.load(seedfile)['x'].copy();d=D[-1];obj=np.bincount(d.ids,d.wg*d.mult,minlength=nv+1)[:-1]*np.pi**2/(128*d.n*d.n)
best=0;bestx=x.copy(); allcuts=[];ncut=0;best_score=0.;proposal=None;tag=sys.argv[2]
# Real Gram residuals require complex eigenvectors only for those tests that fail.
def matrices(d,xx,rows):
 H=np.zeros((len(rows),d.n,d.n),complex);H[:,d.j,d.k]=.5j*xx[d.rr[rows]];return H+H.conj().swapaxes(1,2)
def norm(d,xx,rows):
 H=matrices(d,xx,rows);iv=1/np.sqrt(d.d[rows]); return -np.linalg.eigvalsh(H*iv[:,None,:]*iv[:,:,None])[:,0]
def optimal(d,H,diag):
 batch=len(H);ind=np.arange(d.n);row=diag.copy();I=np.eye(d.n);eig=np.linalg.eigvalsh(H+I*row[:,:,None])[:,0];row+=np.maximum(0,-eig+0.00015)[:,None]+.00012
 for mu in [.00012,.000022,.0000035,.00000045]:
  for _ in range(10):
   H[:,ind,ind]=row;inv=np.linalg.inv(H);g=mu*inv[:,ind,ind].real-1
   step=np.linalg.solve(mu*abs(inv)**2,g[:,:,None])[:,:,0];sz=np.sqrt(np.maximum(0,np.sum(g*step,axis=1)/mu));row+=step*np.where(sz<.32,1,.98/(1+sz))[:,None];
   if max(sz)<.10:break
 H[:,ind,ind]=row;iv=np.linalg.inv(H);h=np.sqrt(np.maximum(iv[:,ind,ind].real,1e-13));a=-iv[:,d.j,d.k].imag/(h[:,d.j]*h[:,d.k]);return row,a

def assess(d,x,full,it):
 xx=np.r_[x,0][d.ids]*d.mult; rows=np.arange(d.m) if full else d.active
 norms=np.concatenate([norm(d,xx,c) for c in np.array_split(rows,1+len(rows)//280)]);worst=norms.max(); ix=np.flatnonzero(norms>(.995 if it==0 else .99945));
 if len(ix)>(2200 if it==0 else 220):
  order=ix[np.argsort(norms[ix])]; ix=np.r_[order[-(1250 if it==0 else 135):],rng.choice(order[:-(1250 if it==0 else 135)],min(len(order)-(1250 if it==0 else 135),(900 if it==0 else 85)),replace=False)]
 cuts=[]
 for js in np.array_split(ix,1+len(ix)//45):
  if not len(js):continue
  rs=rows[js];H=matrices(d,xx,rs);ds,pr=optimal(d,H,d.d[rs]*norms[js,None]); ns=np.sum(ds,axis=1);update=ns<norms[js];d.d[rs[update]]=ds[update]/ns[update,None];norms[js[update]]=ns[update];pat=d.rr[rs];a=np.zeros((len(rs),nv+1));np.add.at(a,(np.arange(len(rs))[:,None],d.ids[pat]),pr*d.mult[pat]);a=a[:,:-1];cost=a@x;cuts.append(a[cost>(.995 if it==0 else .99955)])
 if full:
  ids=np.flatnonzero(norms>.9978);pos=ids[np.argsort(norms[ids])];high=pos[-850:];rs=pos[:-850];sample=rng.choice(rs,min(700,len(rs)),replace=False);d.active=np.unique(np.r_[high,sample,rows[ix]]).astype(int)
 return norms.max(),[c for c in cuts if len(c)]
pen=float(os.environ.get('PEN','30'));par=clarabel.DefaultSettings();par.verbose=False;par.max_threads=1;par.tol_feas=1e-8;par.tol_gap_abs=1e-8
from scipy.optimize import minimize
y=np.empty(0);pen=30
for it in range(42):
 full=it%7==0
 if full and it and proposal is not None:x=bestx+(.2 if it<21 else .38)*(proposal-bestx)
 worst=0;new=[]
 for d in D:
  v,cc=assess(d,x,full,it);worst=max(worst,v);new+=cc
 if not full and obj@x/worst>best_score:
  best_score=obj@x/worst;proposal=x.copy()
 if full:
  value=obj@x/worst;best_score=0.;proposal=None
  if value>best:
   best=value;bestx=x/worst;np.savez(r/(tag+'-best.npz'),x=bestx,area=best,**{f'd{d.l}':d.d for d in D})
 if len(new):allcuts.append(sparse.csr_matrix(np.vstack(new)));ncut+=sum(len(t) for t in new)
 print(it,full,round(best,9),round(obj@x,8),round(worst,7),ncut,round(time.monotonic()-start,1),flush=True)
 if not allcuts:break
 A=sparse.vstack(allcuts,format='csr');AT=A.T.tocsr();b=1.-A@bestx;radius=.0015 if it<18 else .0025; y=np.r_[y,np.zeros(len(b)-len(y))]
 def dual(y):
  q=obj-AT@y; z=np.clip(q/pen,-radius,radius);return (b@y+(q-.5*pen*z)@z,b-A@z)
 sol=minimize(dual,y,method='L-BFGS-B',jac=True,bounds=[(0,None)]*len(y),options=dict(ftol=4e-13,gtol=2e-7,maxiter=140 if it<8 else 75,maxcor=16));y=sol.x;v=bestx+np.clip((obj-AT@y)/pen,-radius,radius)
 if it%14==10:
  take=(y>2e-6)|(1-A@v<.00065);allcuts=[A[take]];y=y[take];ncut=take.sum()
 x=.85*v+.15*bestx
 if it in (18,45):pen*=.7
 if not full:np.savez(r/(tag+'-raw.npz'),x=x)
