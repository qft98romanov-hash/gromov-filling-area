"""Cut complete cell PSD cones inside a low dimensional affine space of calibration weights."""
from pathlib import Path
import sys,time
import numpy as np
from scipy.optimize import linprog
start=time.monotonic();typ,tag,*paths=sys.argv[1:];S=[np.load(p) for p in paths];X=np.vstack([s['x'] for s in S]);base=X[0].copy();X[1:]-=base;Q=[];rng=np.random.default_rng(144);cuts=[];bds=[]
for l in range(3):
 q=np.load(f'{typ}{l}.npz'); n=int(q['n']);rr=q['rr'];j,k=np.triu_indices(n,1);ids=q['ids'];den=q['den'];ds=np.stack([s[f'd{l}'] for s in S]);ds/=ds.sum(2)[:,:,None];d0=ds[0].copy();ds[1:]-=d0;ds[0]=0;w=np.where(den>0,X[:,ids]/np.maximum(den,1),0);Q.append((n,l,rr,j,k,d0,ds,w));
 if l==2:obj=np.bincount(ids+1,q['weight']/np.maximum(den,1),minlength=len(base)+1)[1:]@X.T*np.pi**2/(128*n*n)
active=[None]*3; a=np.zeros(len(X));best=0
for it in range(80):
 full=it%7==0;norms=[];dmat=[];nsave=0
 for n,l,rr,j,k,d0,ds,w in Q:
  rows=np.arange(len(rr)) if full else active[l];diag=d0+(a@ds.reshape(len(X),-1)).reshape(d0.shape);weight=w[0]+a@w;diag=np.maximum(diag,1e-12);dmat.append(diag);N=[]
  def ev(rows,vec=False):
   inv=1/np.sqrt(diag[rows]);b=.5j*weight[rr[rows]]*inv[:,j]*inv[:,k];H=np.zeros((len(rows),n,n),complex);H[:,j,k]=b;H+=H.conj().swapaxes(1,2)
   if vec:return np.linalg.eigh(H)[1][:,:,0]*inv
   return -np.linalg.eigvalsh(H)[:,0]
  for sl in np.array_split(rows,1+len(rows)//500):N.append(ev(sl))
  N=np.concatenate(N);norms.append(N.max()); order=np.argsort(N);hi=order[-min(50,len(N)):]; ix=order[N[order]>max(.99915,N.max()-.0018)];rem=np.setdiff1d(ix,hi);sel=np.r_[hi,rng.choice(rem,min(60,len(rem)),replace=False)];rs=rows[sel];v=ev(rs,True);dco=abs(v)**2;wco=-np.imag(v[:,j].conj()*v[:,k]);const=np.sum(dco*d0[rs],axis=1)+(wco*w[0,rr[rs]]).sum(1);co=np.stack([(dco*d[rs]).sum(1)+(wco*z[rr[rs]]).sum(1) for d,z in zip(ds,w)],axis=1);cuts.append(-co);bds.append(const);nsave+=len(rs)
  if full:
   h=order[-1000:];rest=order[-min(11000,len(N)):-1000];active[l]=np.sort(np.r_[h,rng.choice(rest,min(1200,len(rest)),replace=False)])
 score=(obj[0]+a@obj)/max(norms)
 if full and score>best:
  best=score;np.savez(tag,x=(base+a@X)/max(norms),area=score,alpha=a,**{f'd{l}':d for l,d in enumerate(dmat)})
 print(it,full,round(score,9),round(best,9),round(obj[0]+a@obj,9),[round(v,7) for v in norms],np.round(a,2),round(time.monotonic()-start,1),flush=True)
 A=np.vstack(cuts);b=np.concatenate(bds);o=linprog(-obj,A_ub=A,b_ub=b,bounds=[(-.02,.02)]+[(-1.75,2.5)]*(len(X)-1),method='highs');
 if not o.success:break
 a=o.x
