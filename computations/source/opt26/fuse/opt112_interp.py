import sys,time
import numpy as np
from pathlib import Path
from scipy.optimize._highspy._core import _Highs
from scipy.sparse import csr_matrix
b=int(sys.argv[1]);s=np.load('data112.npz' if b==1 else f'data112-band{b}.npz');pre=np.load(f'prepared112-{b}.npz');d=pre['diag'];p0=pre['p'];rr=s['rr'];free=s['free'];M,n=d.shape;k=len(free);t0=time.monotonic();ids=np.full(len(p0),k);ids[free]=np.arange(k);leg=p0.copy();leg[free]=0;patt=ids[rr];wts=1.*np.ones_like(rr);wts[patt==k]=leg[rr[patt==k]]
O=np.r_[s['w'][free],s['w']@leg]*np.pi**2/(128*n*n)
y0=np.r_[p0[free],1.];y=y0.copy();c0=y0.copy();N=len(y);ix=np.arange(N,dtype=np.int32);j,l=np.triu_indices(n,1)
sq=1/np.sqrt(d);slf=sq[:,j]*sq[:,l];best=0;seen=set()
def box(c,r):
 lo=c-r;hi=c+r;lo[-1]=.98;hi[-1]=1.
 return lo,hi
h=_Highs()
for key,val in (('threads',1),('log_to_console',False),('primal_feasibility_tolerance',1e-9),('dual_feasibility_tolerance',1e-9)):h.setOptionValue(key,val)
lim=.000012 if b==2 else .000008
h.addVars(N,*box(c0,lim));h.changeColsCost(N,ix,-O)
def eval_(y,which,thresh,num=1):
 p=np.r_[y,1.];q=p[patt[which]]*wts[which]
 H=np.zeros((len(which),n,n),dtype=np.complex128);H[:,j,l]=.5j*q*slf[which];H+=H.conj().transpose(0,2,1)
 lam,V=np.linalg.eigh(H);norm=-lam[:,0];cnew=[]
 for iz,ri in enumerate(which):
  for a in range(num):
   if -lam[iz,a]<thresh:continue
   vv=V[iz,:,a]*sq[ri];dv=(vv[j].conj()*vv[l]).imag*wts[ri];coef=np.bincount(patt[ri],weights=dv,minlength=N);cnew.append(coef)
 if cnew:
  A=csr_matrix(cnew);nr=len(cnew);h.addRows(nr,np.full(nr,-np.inf),np.ones(nr),A.nnz,A.indptr,A.indices,A.data)
 return norm
active=np.arange(M)
for it in range(155 if b==1 else 90):
 if b==1 or it%6==0:
  allrows=True;active=np.arange(M)
 else:allrows=False
 chunks=np.array_split(active,max(1,(len(active)+79)//80))
 nm=np.concatenate([eval_(y,chunk,.990 if it==0 else .9999999,4 if it==0 or b==1 else 2) for chunk in chunks])
 worst=max(y[-1],nm.max());score=O@y/worst
 if it==0:basecosts=nm.copy()
 if allrows and it>0:
  lt=nm>1;portion=min(1.,np.min((1.-basecosts[lt])/(nm[lt]-basecosts[lt])) if lt.any() else 1.)
  part=max(0.,portion*.999995)
  yf=y0+part*(y-y0);blend=O@yf
  if blend>best:
   best=blend; zpf=leg*yf[-1];zpf[free]=yf[:-1]
   np.savez(f'interp112-{b}.npz',p=zpf,d=d,area=best,r=yf[-1])
   c0=yf.copy()
 if allrows and score>best:
  best=score;np.savez(f'interp112-{b}.npz',p=(np.r_[y,1][ids]*np.where(ids==k,leg,1))/worst,d=d,area=best,r=y[-1]/worst)
  c0=y/worst
 if allrows and b==2:
  rank=np.argsort(nm);active=np.unique(np.r_[rank[-100:],rank[::max(1,M//80)]])
 print(it,'value',round(score,9),'best',round(best,9),'norm',round(worst,7),'active',len(active),'time',round(time.monotonic()-t0,1),flush=True)
 h.run();ylp=np.array(h.getSolution().col_value)
 if it in (12,25,45,70,100):
  lim=min(.003,1.4*lim);h.changeColsBounds(N,ix,*box(c0,lim))
 if it%4==0:y=.78*c0+.22*ylp
 elif it%4==2:y=.38*c0+.62*ylp
 else:y=ylp
