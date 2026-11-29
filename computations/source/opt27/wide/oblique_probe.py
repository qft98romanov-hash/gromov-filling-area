"""Test oblique exact forms on explicit representatives of tight n=14 cells."""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize_scalar
import json,sys
from fractions import Fraction
from scipy import sparse
P=Path(__file__).resolve().parent;B=P.parent/'bulk'
seed=np.load(sys.argv[1]); base=np.load(B/'real0.npz'); p=np.where(base['den']>0,seed['x'][base['ids']]/np.maximum(1,base['den']),0);g=base['grid']/8;rr=base['rr'];d=seed['d0'];n=14;ii,jj=np.triu_indices(n,1);I=np.eye(n);inds=np.arange(n);lab=np.fromfile(B/'real0.bin','u1').reshape(-1,n)
def matrix(e): 
 H=np.zeros((len(e),n,n),complex);H[:,ii,jj]=.5j*e;return H+H.conj().swapaxes(1,2)
N=[]
for rs in np.array_split(np.arange(len(rr)),120):
 iv=1/np.sqrt(d[rs]);N.extend(-np.linalg.eigvalsh(matrix(p[rr[rs]])*iv[:,None,:]*iv[:,:,None])[:,0])
N=np.array(N);which=np.argsort(-N,kind='stable')[:125]
# Random feasible points near the Chebyshev center of each cell. The average 
# of McShane lower and upper Lipschitz envelopes samples the same open cell.
rng=np.random.default_rng(411);u=np.arange(2*n);dist=abs(u[:,None]-u[None,:]);dist=np.minimum(dist,2*n-dist);profiles=[];rows=[]
for ix in which:
 lb=lab[ix];lo=np.r_[g[lb],-g[lb+1]];hi=np.r_[g[lb+1],-g[lb]];gap=np.min((hi[:,None]-lo[None,:]+dist)[~np.eye(2*n,dtype=bool)]);e=min((hi-lo).min()/10,gap/(6*n));assert e>0
 for z in range(9):
  vals=lo+e+rng.random(2*n)*(hi-lo-2*e);v=lo+e+(vals-lo)*(0.36 if z<5 else .82);v=np.maximum(v.max()*0+lo+e,np.minimum(v,np.min(hi[:,None]-e+dist,axis=0)));pt=np.max(v[:,None]-dist*(1-e/(2*n)),axis=0);pt=(pt[:n]-pt[n:])*.5
  assert (pt>lo[:n]).all() and (pt<hi[:n]).all() and (abs(np.diff(np.r_[pt,-pt[0]]))<=1+1e-12).all()
  profiles.append(pt);rows.append(ix)
X=np.array(profiles);rows=np.array(rows);iv=1/np.sqrt(d[rows]);H=matrix(p[rr[rows]])*iv[:,None,:]*iv[:,:,None]
Y=np.r_[I,-I];G=Y[1:n+1]-Y[:n];slope=X@G.T; eig,vec=np.linalg.eigh(H);v=vec[:,:,0];baseline=(-eig[:,0]).max()
cuts=[];cases=[];grads=[]
for q in [.2,.35,.5,.65,.8,.9]:
 a=(abs(slope)<q)-q
 for r in range(1,8):
  L=(Y[(inds+r)%(2*n)]-Y[(inds+n+1-r)%(2*n)])*.5
  Z=.5j*np.einsum('ti,ij,ik->tjk',a,G,L,optimize=True);Z=(Z-Z.swapaxes(1,2))*iv[:,None,:]*iv[:,:,None];gr=-np.einsum('ti,tij,tj->t',v.conj(),Z,v).real;gs=gr[eig[:,0]<-baseline+3e-6];grads.append([q,r,float(gs.min()),float(gs.max())])
  # First use eigenvalue tangent lower bounds to rank directions cheaply.
  y=linprog([0,1],A_ub=np.c_[gr,-np.ones(len(gr))],b_ub=eig[:,0],bounds=[(-.001,.001),(.92,1.02)],method='highs')
  cases.append((y.fun,q,r,float(y.x[0])))
# Cheap directions get an actual exact floating spectral norm evaluated on all selected profiles.
cases.sort();results=[]
for lb,q,r,lam0 in cases[:12]:
 a=(abs(slope)<q)-q;L=(Y[(inds+r)%(2*n)]-Y[(inds+n+1-r)%(2*n)])*.5
 Z=.5j*np.einsum('ti,ij,ik->tjk',a,G,L,optimize=True);Z=(Z-Z.swapaxes(1,2))*iv[:,None,:]*iv[:,:,None]
 def norm(l):return float((-np.linalg.eigvalsh(H+l*Z)[:,0]).max())
 result=minimize_scalar(norm,method='bounded',bounds=(min(lam0*2,0)-1e-8,max(lam0*2,0)+1e-8),options={'xatol':1e-13})
 results.append((q,r,float(result.x),result.fun,baseline-result.fun));print('candidate',results[-1],flush=True)
# Best direction on the single worst profile including all 9 tested representatives.
one=[]
for q,r,_,_ in grads:
 a=(abs(slope[:9])<q)-q;L=(Y[(inds+r)%(2*n)]-Y[(inds+n+1-r)%(2*n)])*.5
 Z=.5j*np.einsum('ti,ij,ik->tjk',a,G,L,optimize=True);Z=(Z-Z.swapaxes(1,2))*iv[:9,None,:]*iv[:9,:,None]
 def norm(l):return float((-np.linalg.eigvalsh(H[:9]+l*Z)[:,0]).max())
 z=minimize_scalar(norm,method='bounded',bounds=(-.00040,.00040),options={'xatol':1e-13});one.append((q,r,float(z.x),z.fun,baseline-z.fun))
one.sort(key=lambda t:t[3]);results.sort(key=lambda t:t[3]);print('N',len(which),len(X),'init',baseline,'all',results[0],'one',one[0],flush=True);(P/'oblique-results.json').write_text(json.dumps(dict(cells=len(which),profiles=len(X),vmin=baseline,overall=results,single=one[:3],cell=int(which[0]),grid=g.tolist()),indent=2)+'\n')
