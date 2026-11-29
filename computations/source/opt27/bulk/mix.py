"""Mix file-based candidates with individual cellwise trace budgets, then stage for exact verification."""
from pathlib import Path
import numpy as np,sys,time
from scipy.optimize import linprog
st=time.monotonic();typ,tag=sys.argv[1:3];sources=sys.argv[3:];S=[np.load(f) for f in sources];X=np.array([s['x'] for s in S]);nv=X.shape[1];O=None;allnorm=[];D=[]
for l in range(3):
 q=np.load(f'{typ}{l}.npz');n=int(q['n']);rr=q['rr'];j,k=np.triu_indices(n,1);ids=q['ids'];den=q['den'];d0=[s[f'd{l}'] for s in S];weights=np.array([np.where(den>0,x[ids]/np.maximum(1,den),0) for x in X]);ns=[]
 for z,d in enumerate(d0):
  norm=[]
  for t in range(0,len(rr),450):
   sl=slice(t,t+450);inv=1/np.sqrt(d[sl]);b=.5j*weights[z,rr[sl]]*inv[:,j]*inv[:,k];h=np.zeros((len(b),n,n),complex);h[:,j,k]=b;h+=h.conj().swapaxes(1,2);norm.extend(-np.linalg.eigvalsh(h)[:,0]);
  ns.append(np.array(norm))
 allnorm.append(np.array(ns).T);D.append(d0); print('norms',n,[round(a.max(),8) for a in ns],round(time.monotonic()-st,1),flush=True)
 if l==2:O=np.bincount(ids+1,q['weight']/np.maximum(1,den),minlength=nv+1)[1:]*np.pi**2/(128*n*n)
A=np.vstack(allnorm);act=O@X.T;B=np.r_[np.ones(len(A))]; sol=linprog(-act,A_ub=A,b_ub=B,bounds=[(0,None)]*len(S),method='highs');a=sol.x;out=dict(x=X.T@a,area=float(act@a),alpha=a)
for l,d in enumerate(D):
 mat=np.zeros_like(d[0]);N=allnorm[l]
 for t,z in enumerate(a):mat+=(z*N[:,t])[:,None]*d[t]
 mat/=mat.sum(1)[:,None];out[f'd{l}']=mat
np.savez(tag,**out);print('area',out['area'],'weights',a,round(time.monotonic()-st,1),flush=True)
