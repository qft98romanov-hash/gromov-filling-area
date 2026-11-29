"""Three-level optimization on Tang's full grids; cutting planes for disk SDP relaxation."""
from pathlib import Path
from types import SimpleNamespace
from scipy import sparse
import json,sys,time,os
import numpy as np
from scipy.optimize._highspy._core import _Highs
r=Path(__file__).resolve().parents[1]/'bulk'; src=r; orig=r.parents[1]/'opt26'; sys.path.insert(0,str(orig/'rank'/'deps')); import clarabel
start=time.monotonic();rng=np.random.default_rng(88)
D=[]
for l in range(3):
 f=np.load(src/f'fine{l}.npz'); d=SimpleNamespace(n=int(f['n']),rr=f['rr'],grid=f['grid'],ids=f['ids'],den=f['den'],wg=f['weight'],seed=f['p'],d=f['d'],old=f['old_code']); d.m=len(d.rr); d.d/=d.d.sum(1)[:,None]; d.nw=d.ids.max()+1;d.j,d.k=np.triu_indices(d.n,1);d.active=np.arange(0,d.m,max(1,d.m//400));d.l=l;D.append(d)
nv=max(d.nw for d in D);x=np.zeros(nv)
for d in D:
 d.mult=np.where(d.den,1/np.maximum(d.den,1),0);d.ids[d.ids<0]=nv;x[d.ids[d.den==1]]=d.seed[d.den==1]
d=D[-1]; obj=np.bincount(d.ids,d.wg*d.mult,minlength=nv+1)[:-1]*np.pi**2/(128*d.n*d.n)
def loadseed():
 for f in ['qp','candidate']:
  p=r.parent/'joint'/(f+'.npz');
  if p.exists():
   s=np.load(p);print('seed',p,float(s['area']),flush=True)
   for d in D:
    old=np.load(orig/'fuse'/f'data{d.l}.npz');c=np.r_[s['x'],0][old['ids']];c=np.where(old['den']>0,c/np.maximum(1,old['den']),0);new=d.den==1;x[d.ids[new]]=c[d.old[new]]
   break
seed=np.load(sys.argv[1]);x=seed['x'].copy();
for d in D:d.d=seed[f'd{d.l}'];d.d/=d.d.sum(1)[:,None]
from cone_lib import BoundaryCone
bulkobj=obj.copy();cone=BoundaryCone(sys.argv[3],np.load(r/'fine2.npz'),nv);sig=np.r_[-1.,np.ones(cone.n-1)];obj=np.r_[obj,sig*np.pi**2/(2*cone.n)];x=np.r_[x,cone.c]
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
 if len(ix)>(1000 if it==0 else 150):
  order=ix[np.argsort(norms[ix])]; ix=np.r_[order[-(550 if it==0 else 85):],rng.choice(order[:-(550 if it==0 else 85)],min(len(order)-(550 if it==0 else 85),(450 if it==0 else 65)),replace=False)]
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
for it in range(90):
 full=it%8==0
 if full and it and proposal is not None:x=proposal.copy()
 worst=0;new=[]
 for d in D:
  v,cc=assess(d,x[:nv],full,it);worst=max(worst,v);new.extend(np.pad(c,((0,0),(0,cone.n))) for c in cc)
 cn,cm=cone.cuts(x);worst=max(worst,cn);new.append(cm)
 if not full and obj@x/worst>best_score:
  best_score=obj@x/worst;proposal=x.copy()
 if full:
  value=obj@x/worst;best_score=0.;proposal=None
  if value>best:
   best=value;bestx=x/worst;np.savez(r.parent/'tang'/(tag+'-best.npz'),x=bestx[:nv],cap=bestx[nv:],area=bulkobj@bestx[:nv],full=best,**{f'd{d.l}':d.d for d in D})
 if len(new):allcuts.append(sparse.csr_matrix(np.vstack(new)));ncut+=sum(len(t) for t in new)
 print(it,full,round(best,9),round(obj@x,8),round(worst,7),round(cn,7),ncut,round(time.monotonic()-start,1),flush=True)
 if not allcuts:break
 A=sparse.vstack(allcuts,format='csr');AT=A.T.tocsr();b=1.-A@bestx;radius=.0007 if it<20 else .0013; y=np.r_[y,np.zeros(len(b)-len(y))]
 def dual(y):
  q=obj-AT@y; z=np.clip(q/pen,-radius,radius);return (b@y+(q-.5*pen*z)@z,b-A@z)
 sol=minimize(dual,y,method='L-BFGS-B',jac=True,bounds=[(0,None)]*len(y),options=dict(ftol=4e-13,gtol=2e-7,maxiter=140 if it<8 else 75,maxcor=16));y=sol.x;v=bestx+np.clip((obj-AT@y)/pen,-radius,radius)
 if it%14==10:
  take=(y>2e-6)|(1-A@v<.00065);allcuts=[A[take]];y=y[take];ncut=take.sum()
 x=.85*v+.15*bestx
 if it in (18,45):pen*=.7
 if not full:np.savez(r.parent/'tang'/(tag+'-trial.npz'),x=x[:nv],cap=x[nv:],**{f'd{d.l}':d.d for d in D})
