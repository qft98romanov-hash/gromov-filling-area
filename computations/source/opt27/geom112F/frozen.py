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


# Start at an already certified narrower grid, which supplies the center in coefficient space.
sm=np.load(wd/'coarse-map.npy');pre=np.load(wd.parent/'geom112M'/'transferred.npz'); yc=pre['p'][sm[free]];y=yc.copy();best=-1;step=0;cuts=[];rhs=[];pen=175.;ow=clarabel.DefaultSettings();ow.verbose=False;ow.max_threads=1;ow.tol_gap_abs=1e-10;ow.tol_feas=1e-10
def eig(y,dd):
 ws=main+np.r_[y,0][ids];sq=1/np.sqrt(dd);h=np.zeros((M,n,n),complex);h[:,j,l]=.5j*ws*sq[:,j]*sq[:,l];h+=h.conj().swapaxes(1,2);eig,V=np.linalg.eigh(h);v=V[:,:,0]*sq;e=(v[:,j].conj()*v[:,l]).imag;rows=np.stack([np.bincount(row,weights=ee,minlength=k+1)[:k] for row,ee in zip(ids,e)]);return -eig[:,0],rows
for t in range(65):
 if t in (0,22,42):
  y=yc.copy();dd,_,_=oracle(y);dd/=dd.sum(1)[:,None];cuts=[];rhs=[];ncenter=eig(yc,dd)[0]
 v,A=eig(y,dd);cuts.extend(A);rhs.extend(1-v+A@y);over=v>1
 alpha=min(1.,np.min((1-ncenter[over])/(v[over]-ncenter[over])) if np.any(over) else 1.);alpha=max(0,alpha*.999999);pf=yc+alpha*(y-yc);sc=base_score+target@(pf-y0)
 if sc>best:
  best=sc;pp=p0.copy();pp[free]=pf;np.savez(wd/'frozen-best.npz',p=pp,r=1.,d=dd,area=best);yc=pf;ncenter=eig(yc,dd)[0]
 mat=sparse.csc_matrix(np.stack(cuts));b=np.array(rhs);P=sparse.eye(k,format='csc')*pen;sv=clarabel.DefaultSolver(P,-target-pen*yc,mat,b,[clarabel.NonnegativeConeT(len(b))],ow);sol=sv.solve();vec=np.array(sol.x);y=yc+.65*(vec-yc)
 if t%8==6:
  keep=(np.array(sol.z)>1e-9)|(b-mat@vec<.00001);cuts=list(mat[keep].toarray());rhs=list(b[keep])
 if t%10==0:pen*=.82
 print(t,'best',best,'next',base_score+target@(y-y0),'norm',v.max(),'sec',round(time.monotonic()-start,1),flush=True)
