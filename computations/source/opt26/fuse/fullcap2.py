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
nv=368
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

from bisect import bisect_right
sys.path.insert(0,str(root/'oriented'))
from weights import key,geometric_weights
grid=json.loads((root/'oriented/joint_fixed-L2.json').read_text())['grid']
keys=sorted(geometric_weights(56,grid)[0]); indexkey={k:i for i,k in enumerate(keys)}
labs=[bisect_right(grid,4*56-abs(8*i-4))-1 for i in range(56)]
n=57
pairwise=np.array([indexkey[key(56,j-i,labs[i],labs[j],len(grid)-1)] if j<56 else len(keys)+i for i,j in combinations(range(n),2)])
dc=SimpleNamespace(n=n,level=3,m=1)
dc.j,dc.k=np.triu_indices(n,1);dc.rr=pairwise[None,:].astype('int16')
dc.ids=np.r_[dlist[2].ids[:-1],np.arange(312,nv),nv]
dc.mul=np.r_[dlist[2].mul,4*np.ones(56,dtype='int64')]
dc.muls=dc.mul[dc.rr];dc.jids=dc.ids[dc.rr];dc.jids[dc.jids<0]=nv
dc.active=np.arange(1)
dc.diag=np.ones((1,n))/n
sg=np.ones(56,dtype='int64');sg[0]=-1
O[312:nv]=-(4*128*56**2//112)*sg
obj=O[:-1]/(4*128*56**2)
cc=np.array(json.loads((root/'caps/joint_fixed_cap.json').read_text())['c'])/1e12
x0[312:nv]=-cc

from scipy.optimize._highspy._core import _Highs
h=_Highs()
for k,v in (('log_to_console',False),('threads',1),('presolve','off'),('dual_feasibility_tolerance',1e-9),('primal_feasibility_tolerance',1e-9)):
 h.setOptionValue(k,v)
start=np.load(root/'primal2_candidate.npz');x0[:312]=start['x']
for d in dlist:
 d.dmax=start[f'd{d.level}'];d.sq=1/np.sqrt(d.dmax);d.slf=d.sq[:,d.j]*d.sq[:,d.k]
D0=np.array(json.loads((root/'caps/joint_fixed_cap.json').read_text())['d'])/1e12
D0/=D0.sum()
y0=np.r_[x0[:-1],D0];nvar=len(y0);idx=np.arange(nvar,dtype=np.int32)
def limits(y,r):
 lo=y.copy();hi=y.copy()
 lo[:312]-=.00004*r;hi[:312]+=.00004*r
 lo[312:368]-=.0002*r;hi[312:368]+=.0002*r
 lo[368:]=0.00000001;hi[368:]=1.0
 return lo,hi
lo,hi=limits(y0,1);h.addVars(nvar,lo,hi);h.changeColsCost(nv,np.arange(nv,dtype=np.int32),-obj)
h.addRow(1.,1.,57,np.arange(368,nvar,dtype=np.int32),np.ones(57))
pd0=D0[:56]/D0[:56].sum()
for j in range(56):
 h.addRow(pd0[j],pd0[j],2,np.array([368+j,nvar-1],dtype=np.int32),np.array([1.,pd0[j]]))
y=y0.copy()
def test(d,y):
 cand=np.r_[y[:nv],0]
 x=cand[d.ids[:-1]%(nv+1)]*d.mul/4
 H=np.zeros((d.m,d.n,d.n),dtype=np.complex128)
 H[:,d.j,d.k]=1j*d.slf*x[d.rr]*0.5
 H+=H.conj().transpose(0,2,1)
 vals,V=np.linalg.eigh(H);u=V[:,:,0]*d.sq
 pp=(u[:,d.j].conj()*u[:,d.k]).imag*d.muls/4
 a=np.zeros((d.m,nv+1));np.add.at(a,(np.arange(d.m)[:,None],d.jids),pp)
 return -vals[:,0],a[:,:-1]
def local(y):
 d=dc;cand=np.r_[y[:nv],0];w=cand[d.ids[:-1]%(nv+1)]*d.mul/4
 H=np.zeros((57,57),dtype=np.complex128);H[d.j,d.k]=.5j*w[d.rr[0]];H+=H.conj().T;H+=np.diag(y[nv:])
 ls,U=np.linalg.eigh(H)
 # Exact (to floating precision here) optimal 57-by-57 diagonal among scalar multiples
 # of the 56-dimensional old one. The last diagonal entry is determined by Schur.
 L=H.copy();L[np.diag_indices(57)]=0.
 ns=1/np.sqrt(pd0);B=L[:56,:56]*ns[:,None]*ns;ell,E=np.linalg.eigh(B)
 q=abs((E.conj().T)@(ns*L[:56,56]))**2
 lower=-ell[0];upper=lower+1.
 for step in range(56):
  mid=(lower+upper)/2
  if (q/(mid+ell)**2).sum()>1:lower=mid
  else:upper=mid
 alpha=upper+1e-12;beta=(q/(alpha+ell)).sum()
 trace=(alpha+beta);newD=np.r_[alpha*pd0,beta]/trace
 # Test eigenvectors at two metrics, including those of the Schur-optimal diagonal
 # for the current local coefficients. Necessary cuts are valid for every diagonal.
 for diag in (y[nv:],newD):
  inv=1/np.sqrt(np.maximum(diag,1e-12))
  la,V=np.linalg.eigh(L*(inv[:,None]*inv))
  for m in range(4):
   v=V[:,m]*inv
   val=(v[d.j].conj()*v[d.k]).imag*d.muls[0]/4
   coef=np.zeros(nv+1);np.add.at(coef,d.jids[0],val)
   row=np.r_[coef[:-1],-abs(v)**2];row/=np.max(np.abs(row))
   h.addRow(-np.inf,0.,len(row),idx,row)
 return trace,newD
best=0;count=0
for it in range(230):
 norms=[]
 for d in dlist:
  norm,A=test(d,y);norms.append(norm.max());sel=np.flatnonzero(norm>(.997 if not it else 1.+1e-9))
  if len(sel)>250 and it:sel=sel[np.argsort(norm[sel])[-250:]]
  if len(sel):
   S=csr_matrix(A[sel]);n=len(sel);h.addRows(n,np.full(n,-np.inf),np.ones(n),S.nnz,S.indptr,S.indices,S.data)
 nc,localD=local(y);norms.append(nc);worst=max(norms)
 score=obj@y[:nv]*np.pi**2/worst
 if score>best:
  best=score;save=dict(x=y[:nv]/worst,area=score,worst=worst,dcap=localD)
  for d in dlist:save[f'd{d.level}']=d.dmax
  np.savez(root/'fullcap2_candidate.npz',**save)
 print(it,'area',round(score,9),'best',round(best,9),'cap trace',round(localD[-1],7),'norms',np.round(norms,7),'time',round(time.monotonic()-t0,1),flush=True)
 h.run();s=h.getSolution();ylp=np.array(s.col_value);fit=-h.getObjectiveValue()*np.pi**2
 z=np.load(root/'fullcap2_candidate.npz');besty=np.r_[z['x'],z['dcap']]
 if it in (7,15,25,35,45,60,75,90,115,140,170,195):
  lo,hi=limits(besty,min(3,1+.01*it));h.changeColsBounds(nvar,idx,lo,hi)
 if it%5==0:y=.85*besty+.15*ylp
 elif it%5==2:y=.5*besty+.5*ylp
 else:y=ylp
