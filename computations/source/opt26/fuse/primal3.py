import os, sys, json,time, ctypes
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.optimize import linprog
from pathlib import Path
from fractions import Fraction
from itertools import combinations
from types import SimpleNamespace
t0=time.monotonic()
root=Path(__file__).parent
dlist=[];scale=4*10**10
lib=ctypes.CDLL(str((root/'angles.so').resolve())).angles
ip=lambda x:x.ctypes.data_as(ctypes.c_void_p)
lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p]
nv=312
for i in range(3):
 z=np.load(root/f'data{i}.npz'); d=SimpleNamespace(**{k:z[k] for k in z});d.n=int(d.n);d.m=d.rr.shape[0];d.level=i
 d.j,d.k=np.triu_indices(d.n,1)
 d.ids=np.r_[d.ids,nv]
 d.jids=d.ids[d.rr];d.jids[d.jids<0]=nv
 d.mul=np.array([4//v if v>0 else 0 for v in d.den],dtype='int64');d.muls=d.mul[d.rr];dlist.append(d)
 d.active=np.arange(d.m)
 d.p1=d.original
d=dlist[-1];O=np.zeros(nv+1,dtype='int64');np.add.at(O,d.ids[:-1]% (nv+1),d.mul*d.weight);obj=O[:-1]/(4*128*d.n**2)
x0=np.zeros(nv+1)
for d in dlist:
 q=(d.den==1);x0[d.ids[:-1][q]]=d.original[q]
print('base',obj@x0[:-1]*np.pi**2,flush=True)
from scipy.optimize._highspy._core import _Highs
h=_Highs()
for k,v in (('log_to_console',False),('threads',1),('presolve','off'),('dual_feasibility_tolerance',1e-9),('primal_feasibility_tolerance',1e-9)):
 h.setOptionValue(k,v)
start=np.load(root/'primal2_candidate.npz');x0[:-1]=start['x']
lim=.00002*np.ones(nv)
h.addVars(nv,x0[:-1]-lim,x0[:-1]+lim);h.changeColsCost(nv,np.arange(nv,dtype=np.int32),-obj)
for d in dlist:
 d.dmax=d.diag/d.diag.sum(1)[:,None];d.sq=1/np.sqrt(d.dmax);d.slf=d.sq[:,d.j]*d.sq[:,d.k]
for d in dlist:
 old=d.dmax.copy();W=(x0[d.ids[:-1]%(nv+1)]*d.mul/4)[d.rr]
 def metric(Q):
  sq=1/np.sqrt(Q); H=np.zeros((d.m,d.n,d.n),dtype=complex)
  H[:,d.j,d.k]=.5j*W*sq[:,d.j]*sq[:,d.k];H+=H.conj().transpose(0,2,1)
  lam,V=np.linalg.eigh(H);return -lam[:,0],V[:,:,0]
 best,V=metric(old)
 for step in np.r_[.05,.025,.01,.005,.002,.001,.003,.0005,.00025]:
  lam,V=metric(old)
  q=abs(V)**2
  rat=np.log(np.maximum(q,1e-15)/old)
  new=old*np.exp(step*np.clip(rat,-4.,4.));new/=new.sum(1)[:,None]
  test_l,test_v=metric(new);sel=test_l<best;best[sel]=test_l[sel];old[sel]=new[sel]
 print('updated diagonal',d.n,best.max(),flush=True)
 d.dmax=old;d.sq=1/np.sqrt(old);d.slf=d.sq[:,d.j]*d.sq[:,d.k]
def test(d,cand):
 x=cand[d.ids[:-1]%(nv+1)]*d.mul/4
 H=np.zeros((d.m,d.n,d.n),dtype=np.complex128)
 H[:,d.j,d.k]=1j*d.slf*x[d.rr]*0.5
 H+=H.conj().transpose(0,2,1)
 vals,V=np.linalg.eigh(H)
 u=V[:,:,0]*d.sq
 pp=(u[:,d.j].conj()*u[:,d.k]).imag*d.muls/4
 a=np.zeros((d.m,nv+1))
 np.add.at(a,(np.arange(d.m)[:,None],d.jids),pp)
 assert abs(a[:,:-1]@cand[:-1]+vals[:,0]).max()<1e-8
 return -vals[:,0],a[:,:-1]
base=x0.copy();cand=x0.copy();best=0;count=0;idx=np.arange(nv,dtype=np.int32)
for it in range(130):
 norms=[];t1=time.monotonic()
 for d in dlist:
  norm,A=test(d,cand);norms.append(norm.max())
  level=.997 if it==0 else 1.+1e-9
  sel=np.flatnonzero(norm>level)
  if len(sel)>300 and it!=0:
   s=np.argsort(norm[sel]);sel=sel[np.r_[s[-200:],s[:-200:max(1,len(sel)//100)]]]
  if len(sel):
   R=csr_matrix(A[sel]);n=len(sel)
   h.addRows(n,np.full(n,-np.inf),np.ones(n),R.nnz,R.indptr,R.indices,R.data);count+=n
 worst=max(norms);score=obj@cand[:-1]*np.pi**2/worst
 if score>best:
  best=score
  out=dict(x=cand[:-1]/worst,worst=worst,area=score)
  for d in dlist:
   out[f'p{d.level}']=(cand[d.ids[:-1]%(nv+1)]*d.mul/4)/worst
   out[f'd{d.level}']=d.dmax
  np.savez(root/'primal3_candidate.npz',**out)
 print(it,count,'area',round(score,10),'best',round(best,10),'norm',round(worst,10),'time',round(time.monotonic()-t0,1),flush=True)
 h.run();sol=h.getSolution();fit=-h.getObjectiveValue()*np.pi**2
 xLP=np.array(sol.col_value)
 if it in (5,10,18,26,34,43,52,65,80,95,110):
  base[:-1]=np.load(root/'primal3_candidate.npz')['x'];lim=np.minimum(.0003,lim*1.3)
  h.changeColsBounds(nv,idx,base[:-1]-lim,base[:-1]+lim)
 if it<4: cand[:-1]=.5*cand[:-1]+.5*xLP
 elif it%6==3:cand[:-1]=.7*np.load(root/'primal3_candidate.npz')['x']+.3*xLP
 else:cand[:-1]=.75*xLP+.25*np.load(root/'primal3_candidate.npz')['x']
 if fit-best<5e-8:break
