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
def getcuts(d,x,active,q,seed):
 rr=np.ascontiguousarray(d.rr[active]);m=len(active);n=d.n;arr=np.zeros((m,n,2),dtype='int32')
 if seed==0:
  H=np.zeros((m,n,n),dtype=complex);H[:,d.j,d.k]=1j*x[rr]/2;H+=H.conj().transpose(0,2,1);ii=np.arange(n)
  H[:,ii,ii]=d.diag[active]; eig,U=np.linalg.eigh(H);vec=np.ascontiguousarray(U[:,:,0]);init=ip(vec)
 else:init=None
 lib(m,n,ip(rr),ip(x),init,q,40,seed+12+n,ip(arr))
 assert np.max(np.sum(arr.astype('int64')**2,axis=2))<=10**10
 xx=arr[:,:,0].astype('int64');yy=arr[:,:,1].astype('int64')
 ab=(xx[:,d.j]*yy[:,d.k]-yy[:,d.j]*xx[:,d.k])*d.muls[active]
 a=np.zeros((m,nv+1),dtype='int64')
 np.add.at(a,(np.arange(m)[:,None],d.jids[active]),ab)
 return a[:,:-1],arr
pool=[];record=[];rows=[]
best=1e3;cand=x0.copy();best_lower=0
for it in range(100):
 score=0
 for d in dlist:
  curr=cand[d.ids[:-1]% (nv+1)]*d.mul/4
  ai=d.active if it==0 or it%3==0 else d.active
  co,angles=getcuts(d,curr,ai,3 if it==0 else 4,it)
  value=(co@cand[:-1])/scale
  score=max(score,value.max())
  if it==0: sel=np.arange(len(value))
  else:
   sel=np.flatnonzero(value>1.00002)
   if len(sel)>360:sel=sel[np.argsort(value[sel])[-360:]]
  if len(sel):
   pool.append(csr_matrix(co[sel]/scale))
   rows.extend(co[sel]);record.extend((d.level,int(ai[j]),angles[j].tolist()) for j in sel)
 A=vstack(pool,format='csr')
 r=linprog(-obj,A_ub=A,b_ub=np.ones(A.shape[0]),bounds=(-1,1),method='highs',options={'threads':1,'dual_feasibility_tolerance':1e-8})
 assert r.success,r.message
 opt=-r.fun*np.pi**2
 print(it,len(rows),'upper',round(opt,9),'norm',round(score,5),'time',round(time.monotonic()-t0,1),flush=True)
 if opt<best-.000001:
  best=opt
  ys=np.maximum(0,np.round(-r.ineqlin.marginals*10**11)).astype('int64')
  sel=np.flatnonzero(ys);M=len(sel)
  rem=np.asarray(O[:-1],dtype=object)*int(scale)*10**11
  den=4*128*56**2
  for k in sel:rem-=int(ys[k])*np.asarray(rows[k],dtype=object)*den
  up=Fraction(int(sum(ys)),10**11)+Fraction(sum(abs(v) for v in rem),den*scale*10**11)
  cert=dict(exact=str(up),decimal=float(up)*np.pi**2,rows=[list(record[k])+[int(ys[k])] for k in sel])
  (root/'dual_bound.json').write_text(json.dumps(cert,separators=(',',':')))
  print(' exact',len(sel),float(up)*np.pi**2,flush=True)
 if best<6.059 or it>80:break
 # stabilization without weakening upper bound
 xLP=r.x
 if it==0:cand[:-1]=.9*x0[:-1]+.1*xLP
 else:
  eps=.015 if it<8 else (.009 if it<35 else .017)
  spread=xLP-x0[:-1]
  lim=eps*(1.+.5*np.min([2.,max(0,it-10)/25]))
  trust=linprog(-obj,A_ub=A,b_ub=np.ones(A.shape[0]),bounds=list(zip(x0[:-1]-lim,x0[:-1]+lim)),method='highs',options={'threads':1})
  if trust.success:
   cand[:-1]=trust.x
  else:cand[:-1]=.85*x0[:-1]+.15*xLP
 if it in (12,22,35,50):x0[:-1]=.65*x0[:-1]+.35*cand[:-1]
