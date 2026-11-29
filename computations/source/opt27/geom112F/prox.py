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

op=clarabel.DefaultSettings();op.verbose=False;op.max_threads=1;op.tol_gap_abs=2e-10;op.tol_feas=2e-10
# Parallel variant initialized directly at inherited coefficients.
y=y0.copy();center=y0.copy();record=0.;As=[];bs=[];limit=115.;t0=time.monotonic()
smap=np.load(wd/'coarse-map.npy');prevdir=wd.parent/'geom112';prev=np.load(prevdir/'prox-best.npz');old=np.load(prevdir/'prepared112-1.npz');delta=prev['p'][smap[free]]-old['p'][smap[free]];
for step in range(55):
 d,rows,vals=oracle(y);costs=d.sum(1);As.append(rows);bs.append(1-vals+rows@y)
 if step==0:parentcost=costs.copy();d0=d.copy()
 take=costs>1;alpha= min(1.,np.min((1-parentcost[take])/(costs[take]-parentcost[take])) if np.any(take) else 1.);alpha=max(0,alpha*.999999)
 yf=y0+alpha*(y-y0);gain=target@(yf-y0)
 if gain>=record:
  record=gain;center=yf.copy();pp=p0.copy();pp[free]=yf;np.savez(wd/'prox-best.npz',p=pp,d=(1-alpha)*d0+alpha*d,area=base_score+gain,r=1.)
 A=sparse.csc_matrix(np.vstack(As));b=np.concatenate(bs);P=sparse.diags(np.full(k,limit),format='csc');q=-target-limit*center
 solver=clarabel.DefaultSolver(P,q,A,b,[clarabel.NonnegativeConeT(len(b))],op);sol=solver.solve();v=np.array(sol.x);y=.75*v+.25*center
 if step==0:y=y0+delta
 if step%12==9 and len(As)>2:
  keep=(np.array(sol.z)>1e-8)|(b-A@v<1e-5);As=[A[keep].toarray()];bs=[b[keep]]
 if step in (13,27,42):limit*=.75
 print(step,'best',base_score+record,'raw',base_score+target@(y-y0),'cost',costs.max(),'gap',max(costs-vals),'time',round(time.monotonic()-t0,2),flush=True)
