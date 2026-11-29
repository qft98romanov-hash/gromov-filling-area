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


from scipy.optimize import linprog
dirs=[]
smap=np.load(wd/'coarse-map.npy');
for name in ('geom112','geom112Q'):
 for fn in ('prox-best.npz','active112-1.npz'):
  sub=wd.parent/name;old=np.load(sub/'prepared112-1.npz')['p'][smap[free]];v=np.load(sub/fn);delta=v['p'][smap[free]]-float(v['r'])*old
  dirs.append(delta)
basis=np.stack(dirs,axis=1);g=target@basis;print('dir gains',g,flush=True);tot=basis.shape[1]
xx=np.zeros(tot);out=wd/'family.npz';best=base_score;As=[];bs=[];t0=time.monotonic()
for jstep in range(17):
 y=y0+basis@xx; dd,rows,lo=oracle(y);co=dd.sum(1);a=rows@basis
 As.extend(a);bs.extend(1-lo+a@xx)
 if jstep==0: co0=co.copy();d0=dd.copy();np.savez(out,p=p0,d=d0,r=1.,area=best)
 high=co>1;t=max(0,min(1.,np.min((1-co0[high])/(co[high]-co0[high])) if high.any() else 1.));t*=.99999
 cost=base_score+t*(g@xx)
 if cost>best:
  best=cost;pp=p0.copy();pp[free]+=t*basis@xx;np.savez(out,p=pp,d=d0+t*(dd-d0),r=1.,area=best)
 cost2=(base_score+g@xx)/max(1,co.max())
 if cost2>best:
  best=cost2;rr=1/max(1,co.max());pp=p0.copy();pp[free]+=basis@xx;np.savez(out,p=rr*pp,d=rr*dd,r=rr,area=best)
 result=linprog(-g,A_ub=As,b_ub=bs,bounds=[(-3.,3.)]*tot,method='highs');z=result.x
 print(jstep,'best',best,'max',co.max(),'x',xx,'upper',base_score+z@g,'sec',round(time.monotonic()-t0,1),flush=True);xx=z if jstep>3 else z*.65+xx*.35
