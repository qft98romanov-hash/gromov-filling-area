from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
P=Path(__file__).resolve().parent;ch=json.loads((P/'oblique-results.json').read_text());seed=np.load(P/'oblique-seed.npz');f=np.load(P.parent/'bulk/real0.npz');n=14;ii,jj=np.triu_indices(n,1);g=f['grid']/8;labs=np.fromfile(P.parent/'bulk/real0.bin','u1').reshape(-1,n);rr=f['rr'];p=np.where(f['den']>0,seed['x'][f['ids']]/np.maximum(1,f['den']),0);d=seed['d0'];N=[]
for rs in np.array_split(np.arange(len(rr)),125):
 iv=1/np.sqrt(d[rs]);H=np.zeros((len(rs),n,n),complex);H[:,ii,jj]=.5j*p[rr[rs]]*iv[:,ii]*iv[:,jj];H+=H.conj().swapaxes(1,2);N.extend(-np.linalg.eigvalsh(H)[:,0])
ids=np.argsort(-np.array(N))[:125];Y=np.r_[np.eye(n),-np.eye(n)];G=Y[1:n+1]-Y[:n];ig=np.arange(n);rng=np.random.default_rng(22);q,r,lam=ch['overall'][0][:3];L=(Y[(ig+r)%(2*n)]-Y[(ig+n+1-r)%(2*n)])*.5;AA=np.r_[G,-G];margin=1e-7;maxV=(0,None,None);worst=[];rsx=[];fx=[];pr=[]
for i in ids:
 a=labs[i];lo=g[a]+margin;hi=g[a+1]-margin;b=np.ones(2*n)-margin;pr1=[]
 # Random LP-exposed profiles, each kept strictly inside the original cell.
 for rank in range(32):
  objective=rng.standard_normal(n)
  if rank<12:objective=rng.standard_normal(n)@G
  if rank<4:objective=G[rng.integers(n)]*rng.choice([-1,1])
  ret=linprog(objective,A_ub=AA,b_ub=b,bounds=np.c_[lo,hi],method='highs');assert ret.success
  v=np.abs(G@ret.x);pr1.append(v<q); 
 patterns=np.unique(pr1,axis=0);iv=1/np.sqrt(d[i]);row=np.zeros((n,n),complex);row[ii,jj]=.5j*p[rr[i]];row+=row.conj().T
 for a in patterns:
  z=np.einsum('i,ij,ik->jk',a-q,G,L);D=.5j*(z-z.T);nr=-np.linalg.eigvalsh((row+lam*D)*iv[:,None]*iv[None,:])[0]
  if nr>maxV[0]:maxV=(float(nr),int(i),a.tolist())
  fx.append(D*iv[:,None]*iv[None,:]);rsx.append(row*iv[:,None]*iv[None,:]);pr.append(float(nr))
 worst.append((float(max(pr[-len(patterns):])),int(i),len(patterns))); 
print('before',max(N),'proposal',maxV,'patterns',len(fx),flush=True)
from scipy.optimize import minimize_scalar
fx=np.stack(fx);rsx=np.stack(rsx)
def ev(l):return float((-np.linalg.eigvalsh(rsx+l*fx)[:,0]).max())
o=minimize_scalar(ev,method='bounded',bounds=(-.00010,.00010),options={'xatol':1e-13});print('stress optimal',float(o.x),float(o.fun),flush=True)
(P/'oblique-stress.json').write_text(json.dumps(dict(baseline=max(N),old=ch['overall'][0],fixed_dir_max=maxV,patterns=len(fx),best_lam=o.x,best=o.fun),indent=2)+'\n')
