import os, sys, json,time, ctypes
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.optimize import linprog
from pathlib import Path
from fractions import Fraction
from itertools import combinations
from types import SimpleNamespace
t0=time.monotonic()
here=Path(__file__).resolve().parent;root=here.parents[1]/'opt26'/'fuse'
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
from scipy.optimize._highspy._core import _Highs
def make(bounds):
 h=_Highs()
 for k,v in (('log_to_console',False),('threads',1),('presolve','off'),('dual_feasibility_tolerance',1e-8)):
  h.setOptionValue(k,v)
 h.addVars(nv,np.full(nv,-bounds),np.full(nv,bounds));h.changeColsCost(nv,np.arange(nv,dtype=np.int32),-obj)
 return h
h=make(1.);g=make(1.)
g.changeColsCost(nv,np.arange(nv,dtype=np.int32),np.zeros(nv))
g.addCol(1.,0.,1e4,0,np.array([],dtype=np.int32),np.array([],dtype=float))
local=(.0018+.1*abs(x0[:-1]))
for j in range(nv):
 for s in (1.,-1.):
  g.addRow(-np.inf,s*x0[j],2,np.array([j,nv],dtype=np.int32),np.array([s,-local[j]]))
g.addRow(6.05991/np.pi**2,np.inf,nv,np.arange(nv,dtype=np.int32),obj)

rows=[];record=[]
def add(row,rec):
 n=len(row)
 A=csr_matrix(np.asarray(row)/scale)
 for lp in (h,g):lp.addRows(n,np.full(n,-np.inf),np.ones(n),A.nnz,A.indptr,A.indices,A.data)
 rows.extend(row);record.extend(rec)
base=x0.copy()
def load_cert(path):
 cert=json.loads(path.read_text()); co=[]; rec=[]
 for level,ix,axy,y in cert['rows']:
  d=dlist[level];arr=np.array(axy,dtype='int64');x,z=arr.T
  ab=(x[d.j]*z[d.k]-z[d.j]*x[d.k])*d.muls[ix];out=np.zeros(nv+1,dtype='int64');np.add.at(out,d.jids[ix],ab)
  co.append(out[:-1]);rec.append((level,ix,axy))
 add(co,rec)
for path in ['dual2_bound.json','dual3_bound.json','dual4_bound.json','dual5_bound.json','deliverable/upper312.json']:
 load_cert(root/path)
cand=x0.copy();best=100; idx=np.arange(nv,dtype=np.int32)
for it in range(180):
 sc=0;vparts=[]; t1=time.monotonic()
 for d in dlist:
  curr=cand[d.ids[:-1]%(nv+1)]*d.mul/4
  ai=d.active;co,angles=getcuts(d,curr,ai,4 if it else 3,it)
  value=(co@cand[:-1])/scale;sc=max(sc,value.max())
  if it==0:sel=np.flatnonzero(value>.991)
  else:
   sel=np.flatnonzero(value>1.000015)
   if len(sel)>270:
    ss=np.argsort(value[sel]);step=max(1,len(sel)//100)
    sel=sel[np.r_[ss[-170:],ss[:-170:step]]]
  if len(sel):add(co[sel],[(d.level,int(ai[j]),angles[j].tolist()) for j in sel])
 if it>0 and it%7==0 and (root/'dual4_bound.json').exists():load_cert(root/'dual4_bound.json')
 h.run();sol=h.getSolution();opt=-h.getObjectiveValue()*np.pi**2
 print(it,len(rows),'upper',round(opt,9),'norm',round(sc,6),'time',round(time.monotonic()-t0,1),flush=True)
 if opt<best-1e-7:
  best=opt
  ys=np.maximum(0,np.round(-np.array(sol.row_dual)*10**11)).astype('int64');sel=np.flatnonzero(ys)
  rem=np.asarray(O[:-1],dtype=object)*int(scale)*10**11;den=4*128*56**2
  for k in sel:rem-=int(ys[k])*np.asarray(rows[k],dtype=object)*den
  up=Fraction(int(sum(ys)),10**11)+Fraction(sum(abs(v) for v in rem),den*scale*10**11)
  cert=dict(exact=str(up),decimal=float(up)*np.pi**2,rows=[list(record[k])+[int(ys[k])] for k in sel])
  (here/'dual_bound.json').write_text(json.dumps(cert,separators=(',',':')))
 if best<6.05990:break
 xlp=np.array(sol.col_value)
 if it%8==0: cand[:-1]=.96*x0[:-1]+.04*xlp
 else:
  g.run();solg=g.getSolution();print(' trust',solg.col_value[-1],flush=True);cand[:-1]=solg.col_value[:-1]
