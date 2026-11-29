from pathlib import Path
import os,sys,json
from itertools import combinations
import numpy as np
from scipy.linalg import cho_factor,cho_solve,LinAlgError
from functools import lru_cache
from verify_double import verify as exact
import joint_cert as jc
from optimize_cap import W,basefile,Q
from conditional import details
n=len(W);m=n+2;nb=2*n+1
N=m+nb;objective=np.r_[[-1],np.ones(n-1),np.zeros(n),.5]
I=np.r_[np.arange(n),np.arange(n+1)];J=np.r_[np.repeat(n,n),np.repeat(n+1,n+1)]

def construct(x):
 B=np.zeros((m,m));B[:n,:n]=W;B[I,J]=-x;B[J,I]=x;return B

@lru_cache(maxsize=1000)
def derivative_info(cs):
 k=len(cs);us=np.array([c[0] for c in cs],dtype=int);vs=np.array([c[1] for c in cs],dtype=int);co=np.array([c[2] for c in cs]);cu=np.array([c[3] for c in cs]);dd=np.arange(m)
 ii=np.r_[dd,us,I];jj=np.r_[dd,vs,J];u=np.r_[np.ones(m),-co,np.full(nb,-.5j)];v=u.conj().copy();v[:m]=0
 return us,vs,co,cu,m+k,(ii,jj,u),(jj,ii,v)

def local(B,v,cs,der):
 us,vs,co,cut,mk,aq,bq=derivative_info(tuple(cs));d,t=v[:m],v[m:];gap=1-d.sum()+cut@t
 if gap<=0 or np.any(t<=0):return np.inf
 H=B*.5j;H[np.arange(m),np.arange(m)]=d;H[us,vs]-=co*t;H[vs,us]-=co.conj()*t
 try:C,L=cho_factor(H,lower=True)
 except LinAlgError:return np.inf
 f=-(2*np.log(C.diagonal().real).sum()+np.log(gap)+np.log(t).sum())
 if not der:return f
 Z=cho_solve((C,L),np.eye(m));bc=np.r_[np.ones(m),-cut]; full=mk+nb
 grad=np.zeros(full);hess=np.zeros((full,full))
 for i,j,a in (aq,bq):
  grad-=(a*Z[j,i]).real
  for k,l,b in (aq,bq):
   hess+=(a[:,None]*b[None,:]*Z[j[:,None],k]*Z[l[None,:],i[:,None]]).real
 grad[:mk]+=bc/gap;grad[m:mk]-=1/t
 hess[:mk,:mk]+=np.outer(bc,bc)/gap**2;hess[np.arange(m,mk),np.arange(m,mk)]+=1/t**2
 return f,grad[:mk],grad[mk:],hess[:mk,:mk],hess[:mk,mk:],hess[mk:,mk:]
jc.construct=construct;jc.sig=objective;jc.local=local

def main(src,target):
 data=json.loads(Path(src).read_text());mapping={tuple(x['path']):x['pair'] for x in data['splits']};arcs=[];vs=[];c=np.zeros(nb)
 # Starting from all-zero columns. The old spare parent row can be split freely between the two new fields.
 for l in data['leaves']:
  path=l['path'];arcs.append(details([(*mapping[tuple(path[:k])],x) for k,x in enumerate(path)]));d=l['d'];vs.append(np.r_[d[:-1],.5*d[-1],.5*d[-1],l['t']]/Q)
 best=0
 for mu in [3e-5,1e-5,3e-6,1e-6,3e-7,1e-7,3e-8,1e-8,3e-9,1e-9,3e-10,1e-10]:
  for it in range(40):
   try:f,sc,sl,slope=jc.objective(c,vs,arcs,mu,True)
   except LinAlgError:break
   if -slope<1e-8:break
   a=1
   while a>1e-9:
    ct=c+a*sc;vt=[v+a*q for v,q in zip(vs,sl)]
    if jc.objective(ct,vt,arcs,mu,False)<=f+.02*a*slope:break
    a*=.5
   if a<=1e-9:break
   c,vs=ct,vt
  print('mu',mu,it,float(objective@c),flush=True)
  if objective@c<=best:continue
  for shrink in [1-1e-8,1-1e-6,1-1e-4]:
   cc=np.rint(c*Q*shrink).astype('int64');record={'Q':Q,'parent_column':cc[:n].tolist(),'child_column':cc[n:].tolist(),'splits':data['splits'],'leaves':[]}
   for leaf,v in zip(data['leaves'],vs):record['leaves'].append({'path':leaf['path'],'d':np.ceil((v[:m]+3e-12)*Q).astype('int64').tolist(),'t':np.round(v[m:]*Q).astype('int64').tolist()})
   tmp=Path(target+'.tmp');tmp.write_text(json.dumps(record,separators=(',',':')))
   try:count,gain,rho=exact(basefile,tmp)
   except AssertionError:continue
   tmp.replace(target);best=float(gain)*2*n;print('exact',count,rho,float(rho)*np.pi**2,'b',c[-1],flush=True);break
if __name__=='__main__':main(*sys.argv[1:])
