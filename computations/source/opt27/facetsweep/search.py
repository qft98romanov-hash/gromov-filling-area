"""Finite-dimensional trust-region search with directions stratified by distance to the four facets."""
from pathlib import Path
import time,sys
from types import SimpleNamespace
import numpy as np
from scipy.optimize import linprog
base=Path(__file__).resolve().parents[1]/'bulk'
srcs=[base/'group45.npz',base/'dual-trial.npz',base/'d64.npz',base.parent/'joint'/'m4'/'snapshot-A.npz']
S=[np.load(s) for s in srcs]
x=S[0]['x']
D=[];dirs=[];start=time.monotonic()
for l in range(3):
 s=np.load(base/f'fine{l}.npz');n=int(s['n']);ids=s['ids'];den=s['den'];p=s['keys'];g=s['grid']/8;k=p[:,0];xx=(g[p[:,1]]+g[p[:,1]+1])/2;yy=(g[p[:,2]]+g[p[:,2]+1])/2;slack=np.minimum(k-abs(xx-yy),n-k-abs(xx+yy))
 free=den==1
 for so in S[1:]:
  diff=so['x']-x
  for ix in ((slack<.25)&(k<=n/4),(slack<.25)&(k>n/4),(slack>=.25)&(slack<1.5),(slack>=1.5)&(k<=n/4),(slack>=1.5)&(k>n/4)):
   ids1=ids[ix&free]
   if len(ids1):
    d=np.zeros(len(x));d[ids1]=diff[ids1];dirs.append(d)
 for ix in (slack<.5,(slack>=.5)&(slack<2),slack>=2):
  ids1=ids[ix&free]
  if len(ids1):
   d=np.zeros(len(x));d[ids1]=x[ids1]*.001;dirs.append(d)
 ds=[q[f'd{l}'] for q in S];ds=[a/a.sum(1)[:,None] for a in ds];d=SimpleNamespace(n=n,l=l,ids=ids,den=den,rr=s['rr'],d=ds[0],dd=[q-ds[0] for q in ds[1:]],m=len(ds[0]));d.j,d.k=np.triu_indices(n,1);D.append(d)
 if l==2:obj=np.bincount(ids+1,s['weight']/np.maximum(den,1))[1:]*np.pi**2/(128*n*n)
N=len(dirs)
X=np.array(dirs);K=N+9;gain=np.r_[X@obj,np.zeros(9)]
for d in D:
 nd=np.maximum(1,d.den)
 d.fx=np.where(d.den>0,x[d.ids]/nd,0);d.Q=np.where(d.den>0,X[:,d.ids]/nd,0)
a=np.zeros(K);allcuts=[];allb=[];best=-1;alpha=a.copy();rng=np.random.default_rng(2027)
def append(d,rows,v):
 pat=d.rr[rows];s=(np.conj(v[:,d.j])*v[:,d.k]).imag;ds=abs(v)**2;co=np.zeros((len(rows),K));const=(s*d.fx[pat]).sum(1)-(ds*d.d[rows]).sum(1)
 for j in range(N):co[:,j]=(s*d.Q[j,pat]).sum(1)
 for j,dd in enumerate(d.dd):co[:,N+d.l*3+j]=-(ds*dd[rows]).sum(1)
 allcuts.append(co);allb.append(-const)
for it in range(65):
 full=it%7==0
 worst=0;diags=[]
 for d in D:
  rw=d.fx+a[:N]@d.Q;diag=d.d.copy()
  for j,dd in enumerate(d.dd):diag+=a[N+d.l*3+j]*dd
  if (diag<=0).any():raise ValueError('invalid diagonal')
  diags.append(diag);rows=np.arange(d.m) if full else d.active
  def solve(ix,want):
   iv=1/np.sqrt(diag[ix]);H=np.zeros((len(ix),d.n,d.n),complex);H[:,d.j,d.k]=.5j*rw[d.rr[ix]]*iv[:,d.j]*iv[:,d.k];H+=H.conj().swapaxes(1,2)
   if want:return np.linalg.eigh(H)[1][:,:,0]*iv
   return -np.linalg.eigvalsh(H)[:,0]
  scores=np.concatenate([solve(h,False) for h in np.array_split(rows,1+len(rows)//380)]);worst=max(worst,scores.max());order=np.argsort(scores);sel=order[-40:];pool=order[scores[order]>.99915];pool=np.setdiff1d(pool,sel);sel=np.r_[sel,rng.choice(pool,min(45,len(pool)),False)];ix=rows[sel];append(d,ix,solve(ix,True))
  if full:
   tail=order[-min(8000,len(order)):-800];d.active=np.r_[order[-800:],rng.choice(tail,min(len(tail),750),False)]
 score=((obj@x)+(gain@a))/worst
 if full and score>best:
  best=score;alpha=a.copy();np.savez(Path(__file__).with_name('best.npz'),x=(x+a[:N]@X)/worst,area=score,**{f'd{l}':dd for l,dd in enumerate(diags)})
 print(it,full,best,score,(obj@x)+gain@a,worst,time.monotonic()-start,flush=True)
 limits=[(-.40,1.35)]*N+[(0,1)]*9
 c=np.zeros((3,K))
 for l in range(3):c[l,N+3*l:N+3*l+3]=1
 A=np.vstack([*allcuts,c]);B=np.concatenate([*allb,np.ones(3)])
 sol=linprog(-gain,A_ub=A,b_ub=B,bounds=limits,method='highs')
 if not sol.success:break
 a=.3*alpha+.7*sol.x if it%4 else .65*alpha+.35*sol.x
