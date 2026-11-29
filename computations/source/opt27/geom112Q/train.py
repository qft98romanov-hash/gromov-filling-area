import sys,time
import numpy as np
from pathlib import Path
from scipy.optimize._highspy._core import _Highs
from scipy.sparse import csr_matrix
b=int(sys.argv[1]);s=np.load('data112.npz' if b==1 else f'data112-band{b}.npz');pre=np.load(f'prepared112-{b}.npz');M,n=pre['diag'].shape;p0=pre['p'];rr=s['rr'];free=s['free'];k=len(free);t0=time.monotonic();ids=np.full(len(p0),k);ids[free]=np.arange(k);leg=p0.copy();leg[free]=0;patt=ids[rr];wts=np.ones_like(rr,dtype=float);wts[patt==k]=leg[rr[patt==k]]
O=np.r_[s['w'][free],s['w']@leg]*np.pi**2/(128*n*n)
y0=np.r_[p0[free],1.];y=y0.copy();c0=y0.copy();N=len(y);ix=np.arange(N,dtype=np.int32);j,l=np.triu_indices(n,1);ii=np.arange(n);best=0
def box(c,r):
 lo=c-r;hi=c+r;lo[-1]=.985;hi[-1]=1.
 return lo,hi
h=_Highs()
for key,val in (('threads',1),('log_to_console',False),('primal_feasibility_tolerance',1e-9),('dual_feasibility_tolerance',1e-9)):h.setOptionValue(key,val)
lim=.00005
h.addVars(N,*box(c0,lim));h.changeColsCost(N,ix,-O)
def eval_(y,which,initmu,endmu):
 p=y[patt[which]]*wts[which]
 m=len(which);H=np.zeros((m,n,n),dtype=complex);H[:,j,l]=.5j*p;H+=H.conj().transpose(0,2,1)
 d=np.abs(H).sum(2)+initmu
 for mu in np.geomspace(initmu,endmu,int(np.ceil(np.log(initmu/endmu)/np.log(6)))+1):
  for step in range(15):
   H[:,ii,ii]=d
   inv=np.linalg.inv(H);gr=mu*inv[:,ii,ii].real-1
   ds=np.linalg.solve(mu*abs(inv)**2,gr[:,:,None])[:,:,0]
   norm=np.sqrt(np.maximum((gr*ds).sum(1)/mu,0));d+=np.where(norm<.4,1,1/(1+norm))[:,None]*ds
   if norm.max()<.02:break
 H[:,ii,ii]=d
 eig=np.linalg.eigvalsh(H)[:,0];safe=d+np.maximum(0,1e-12-eig)[:,None]
 inv=np.linalg.inv(H);sd=1/np.sqrt(inv[:,ii,ii].real)
 sr=-inv[:,j,l].imag*sd[:,j]*sd[:,l]*wts[which]
 rows=np.stack([np.bincount(patt[ri],weights=v,minlength=N) for ri,v in zip(which,sr)])
 A=csr_matrix(rows);h.addRows(m,np.full(m,-np.inf),np.ones(m),A.nnz,A.indptr,A.indices,A.data)
 return safe, rows@y
older=wd_old=None
from pathlib import Path
older=Path('../geom112');prev=np.load(older/'active112-1.npz');oldp=np.load(older/'prepared112-1.npz')['p']; delta=prev['p'][free]-float(prev['r'])*oldp[free]
for it in range(51):
 active=np.arange(M) if b==1 else np.unique(np.r_[0,np.arange(20)*37%M]);ds,low=eval_(y,active,.010,5e-8)
 worst=max(y[-1],ds.sum(1).max());score=O@y/worst
 if it==0:
  based=ds.copy();parentcost=ds.sum(1)
 if b==1 and it:
  curr=ds.sum(1);lt=curr>1;step=min(1.,np.min((1.-parentcost[lt])/(curr[lt]-parentcost[lt])) if lt.any() else 1.)
  t=max(0.,step*.9999);yf=y0+t*(y-y0);val=O@yf
  if val>best:
   best=val;c0=yf;dd=(1-t)*based+t*ds
   x=leg*yf[-1];x[free]=yf[:-1];np.savez(f'active112-{b}.npz',p=x,d=dd,area=best,r=yf[-1])
 if b==1 and score>best:
  best=score;c0=y/worst;x=p0.copy();x=leg*y[-1];x[free]=y[:-1]
  np.savez(f'active112-{b}.npz',p=x/worst,d=ds/worst,area=best,r=y[-1]/worst)
 h.run();ylp=np.array(h.getSolution().col_value);upper=-h.getObjectiveValue()
 print(it,'area',round(score,9),'best',round(best,9),'norm',round(worst,7),'gap',round(worst-low.max(),9),'obj LP',round(upper,8),'time',round(time.monotonic()-t0,1),flush=True)
 if it in (9,19,39,65,95):
  lim=min(.015,1.8*lim);h.changeColsBounds(N,ix,*box(c0,lim))
 if it==0:y=np.r_[y0[:-1]+delta,1.]
 elif it%4==0:y=.75*c0+.25*ylp
 elif it%4==2:y=.35*c0+.65*ylp
 else:y=ylp
