from pathlib import Path
import numpy as np,sys,time
from types import SimpleNamespace
from scipy.optimize import minimize
from scipy.special import logsumexp
stime=time.monotonic();typ,source,tag=sys.argv[1:4];rng=np.random.default_rng(255);ip=np.load(source);seed=ip['x'];nv=len(seed);D=[]
for l in range(3):
 q=SimpleNamespace(**dict(np.load(f'{typ}{l}.npz')));q.n=int(q.n);q.j,q.k=np.triu_indices(q.n,1);q.rot=q.ids[q.rr].astype('int16');q.d=ip[f'd{l}'] if f'd{l}' in ip else q.d/q.d.sum(1)[:,None];q.fx=.5/(np.sqrt(q.d[:,q.j]*q.d[:,q.k])*np.maximum(q.den[q.rr],1));q.fx[q.rot<0]=0;q.rot[q.rot<0]=nv;q.sel=np.array([],dtype=int);D.append(q)
obj=np.bincount(D[-1].ids+1,D[-1].weight/np.maximum(D[-1].den,1),minlength=nv+1)[1:]*np.pi**2/(128*56**2);goal=obj@seed;best=0.;bestx=seed.copy();opt=seed.copy()
def eig(q,x,ix,vec=False):
 n=q.n;A=np.zeros((len(ix),n,n),dtype=complex);A[:,q.j,q.k]=1j*q.fx[ix]*x[q.rot[ix]];A+=A.conj().swapaxes(1,2)
 if vec:
  y,V=np.linalg.eigh(A);return -y[:,0],V[:,:,0]
 return -np.linalg.eigvalsh(A)[:,0]

for outer in range(40):
 xx=np.r_[opt,0];maxn=0;compare=[]
 for q in D:
  norm=np.concatenate([eig(q,xx,np.arange(j,min(len(q.rr),j+600))) for j in range(0,len(q.rr),600)]);maxn=max(maxn,norm.max());compare.append(norm)
 value=goal/maxn
 if value>best:
  best=value;bestx=opt.copy();np.savez(tag+'-best.npz',x=opt/maxn,area=best,**{f'd{l}':q.d for l,q in enumerate(D)})
 print(outer,'full',round(value,9),'best',round(best,9),'time',round(time.monotonic()-stime,1),flush=True)
 for q,norm in zip(D,compare):
  order=np.argsort(norm)[::-1]; retain=q.sel[norm[q.sel]>maxn-.0012];
  if len(retain)>550: retain=retain[np.argsort(norm[retain])[-550:]]
  q.sel=np.unique(np.r_[retain,order[:(160 if outer else 300)],rng.choice(order[:min(len(order),1500)],45,replace=False)])
 center=bestx.copy();step=.00016 if outer<3 else .00035 if outer<8 else .00065 if outer<15 else .001;tau=min(1.6e5,12000*(1.24**outer));
 def fun(y):
  # Every trial vector has exactly the original boundary action.
  d=y*step; x=center+d-seed*((obj@d)/goal);xx=np.r_[x,0.];ms=[];VS=[]
  for q in D:
   val,v=eig(q,xx,q.sel,True);ms.append(val);VS.append(v)
  M=np.max([u.max() for u in ms]); ex=[np.exp(np.maximum(-155,(z-M)*tau)) for z in ms];den=sum(float(e.sum()) for e in ex);cost=M+np.log(den)/tau;grad=np.zeros(nv+1)
  for q,w,v in zip(D,ex,VS):
   edg=(v[:,q.j].conj()*v[:,q.k]).imag*(w/den)[:,None]*(2*q.fx[q.sel]);grad+=np.bincount(q.rot[q.sel].ravel(),weights=edg.ravel(),minlength=nv+1)
  grad=grad[:-1];grad=grad-obj*(grad@seed/goal);return (cost-1)/step,grad
 y0=np.zeros(nv);R=minimize(fun,y0,jac=True,method='L-BFGS-B',bounds=[(-1,1)]*nv,options={'maxiter':40 if outer<6 else 60,'ftol':1e-13,'gtol':1e-8,'maxcor':15});delta=R.x*step;opt=center+delta-seed*(obj@delta/goal)
 # Add interpolated strong candidates if the unconstrained jump overshoots unscreened profiles, only once per sweep.
 if outer%3==2:opt=center+.5*(opt-center)
