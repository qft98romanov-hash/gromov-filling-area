from pathlib import Path
from types import SimpleNamespace
import sys,json,time
import numpy as np
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'opt26'/'rank'/'deps'));import clarabel
wd=Path(__file__).resolve().parent; seed=np.load(wd/'prepared112-1.npz');s=np.load(wd/'data112.npz');rr=s['rr'];M,L=rr.shape; n=112;p0=seed['p'];free=s['free'];k=len(free);j,l=np.triu_indices(n,1);ii=np.arange(n);y0=p0[free];target=np.array(s['w'][free])*np.pi**2/(128*n*n);base_score=s['w']@p0*np.pi**2/(128*n*n)
slots=np.full(len(p0),k);slots[free]=np.arange(k);ids=slots[rr];main=p0[rr].copy();main[ids<k]=0;I=np.eye(n);start=time.monotonic();Hprev=None;Dprev=None

def oracle(y):
 global Hprev,Dprev
 ws=main+np.r_[y,0][ids];H=np.zeros((M,n,n),complex);H[:,j,l]=.5j*ws;H+=H.conj().transpose(0,2,1)
 if Hprev is None:
  d=abs(H).sum(2)+.01;mus=np.geomspace(.01,1e-8,8)
 else:
  d=Dprev.copy();H[:,ii,ii]=d
  lo=np.linalg.eigvalsh(H)[:,0];shift=np.maximum(-lo,0)+5e-8;d+=shift[:,None];mus=[max(1e-6,min(.0001,shift.max()*.02)),2e-7,2e-8]
 for mu in mus:
  for it in range(24):
   H[:,ii,ii]=d;inv=np.linalg.inv(H);g=mu*inv[:,ii,ii].real-1;ds=np.linalg.solve(mu*abs(inv)**2,g[:,:,None])[:,:,0]; sz=np.sqrt(np.maximum((g*ds).sum(1)/mu,0));d+=np.where(sz<.30,1,.97/(1+sz))[:,None]*ds
   if sz.max()<.04:break
 H[:,ii,ii]=d; eig=np.linalg.eigvalsh(H)[:,0];d+=np.maximum(1e-12-eig,0)[:,None];Hprev=H;Dprev=d
 inv=np.linalg.inv(H);fac=1/np.sqrt(inv[:,ii,ii].real);co=-inv[:,j,l].imag*fac[:,j]*fac[:,l];rows=np.stack([np.bincount(inds,weights=w,minlength=k+1)[:k] for inds,w in zip(ids,co)]); val=(co*ws).sum(1)
 return d.copy(),rows,val


import sys
proposal=Path(sys.argv[1]); q=np.load(proposal); p_prev=np.load(proposal.parent/'prepared112-1.npz')['p'];delta=q['p'][free]-float(q['r'])*p_prev[free]
x=y0.copy();best=base_score;out=wd/'transferred.npz';
for a in [0.,1.,2.75,.75,1.6]:
 xx=x+a*delta; dd,_,_=oracle(xx);co=dd.sum(1)
 if a==0: d0=dd.copy();co0=co.copy();np.savez(out,p=p0,d=d0,r=1.,area=best);continue
 high=co>1; t=max(0,min(1.,np.min((1-co0[high])/(co[high]-co0[high])) if high.any() else 1.)); t*=.99999
 cost=base_score+t*a*target@delta
 if cost>best:
  best=cost;pp=p0.copy();pp[free]+=a*t*delta;np.savez(out,p=pp,d=d0+t*(dd-d0),r=1.,area=best)
 cost2=(base_score+a*target@delta)/max(1,co.max())
 if cost2>best:
  best=cost2;rr=1/max(1,co.max()); pp=p0.copy();pp[free]+=a*delta;np.savez(out,p=rr*pp,d=rr*dd,r=rr,area=best)
 print('scale',a,'max',co.max(),'best',best,flush=True)
