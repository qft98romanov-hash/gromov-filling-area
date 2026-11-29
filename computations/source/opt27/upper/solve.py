import os,sys,time,json,ctypes,math
from pathlib import Path
from fractions import Fraction
from collections import defaultdict
from types import SimpleNamespace
from itertools import combinations
from bisect import bisect_right
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize._highspy._core import _Highs
R=Path(__file__).resolve().parents[2];old=R/'opt26/fuse';home=Path(__file__).resolve().parent
N=int(sys.argv[1]); L=N==368
sys.path.insert(0,str(old/'oriented'))
from weights import geometric_weights,key
lib=ctypes.CDLL(str(old/'angles.so')).angles
ip=lambda x:x.ctypes.data_as(ctypes.c_void_p)
lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p]
DS=[];x0=np.zeros(N+1)
for i in range(3):
 z=np.load(old/f'data{i}.npz'); d=SimpleNamespace(**{k:z[k] for k in z});d.n=int(d.n);d.m=len(d.rr);d.level=i;d.ids[d.ids<0]=N;d.mult=4//np.maximum(d.den,1);d.mult[d.den==0]=0
 c=json.loads((old/f'verified-primal-final/optimized-L{i}.json').read_text());free=(d.den==1);x0[d.ids[free]]=np.array(c['p'])[free]/c['T'];DS.append(d)
d=DS[-1];den=4*128*56**2;O=np.zeros(N+1,dtype='int64');np.add.at(O,d.ids,d.weight*d.mult)
if L:
 grid=c['grid']; keys={k:i for i,k in enumerate(sorted(geometric_weights(56,grid)[0]))};labs=[bisect_right(grid,224-abs(8*i-4))-1 for i in range(56)];p=[keys[key(56,j-i,labs[i],labs[j],len(grid)-1)] if j<56 else len(keys)+i for i,j in combinations(range(57),2)];cap=SimpleNamespace(n=57,m=1,ids=np.r_[d.ids,np.arange(312,368)],mult=np.r_[d.mult,np.full(56,4)],rr=np.array([p],dtype='int16'),level=3); DS.append(cap); sg=np.ones(56,dtype='int64');sg[0]=-1;O[312:N]=-sg*(den//112);c=json.loads((R/'opt26/report/lower_cap.json').read_text()); x0[312:N]=-np.array(c['c'])/c['Q']
for d in DS:
 d.i,d.j=np.triu_indices(d.n,1);d.jid=d.ids[d.rr];d.muls=d.mult[d.rr]
obj=O[:-1]/den; unit=4*10**10; Y=10**11
rows=[]; rec=[];seen=set()
def append(l, ix, z):
 d=DS[l];z=np.asarray(z,dtype='int32');s=(l,ix,z.tobytes())
 if s in seen:return
 seen.add(s);a,b=z.astype('int64').T;rr=np.zeros(N+1,dtype='int64');np.add.at(rr,d.jid[ix],(a[d.i]*b[d.j]-a[d.j]*b[d.i])*d.muls[ix]);rows.append(rr[:-1]);rec.append((l,int(ix),z.copy()))
for p in sorted(old.glob('*bound.json')) + sorted(home.glob('upper*.json')):
 z=json.loads(p.read_text())
 for l,ix,a,y in z['rows']:
  if l<len(DS):append(l,ix,a)
def lp():
 H=_Highs()
 for k,v in [('log_to_console',False),('threads',1),('presolve','off'),('dual_feasibility_tolerance',3e-9),('primal_feasibility_tolerance',3e-9)]:H.setOptionValue(k,v)
 H.addVars(N,np.full(N,-1.),np.full(N,1.));H.changeColsCost(N,np.arange(N,dtype=np.int32),-obj);return H
def add(H,arr):
 if not len(arr):return
 A=csr_matrix(np.asarray(arr)/unit); H.addRows(len(arr),np.full(len(arr),-np.inf),np.ones(len(arr)),A.nnz,A.indptr,A.indices,A.data)
def export(y):
 ys=np.maximum(0,np.round(y*Y)).astype(np.int64);ind=np.flatnonzero(ys)
 rem=np.asarray(O[:-1],dtype=object)*unit*Y
 for i in ind:rem-=int(ys[i])*rows[i].astype(object)*den
 up=Fraction(int(sum(ys)),Y)+Fraction(sum(abs(t) for t in rem),den*unit*Y); v=float(up)*np.pi**2
 fn=home/f'upper{N}.json'
 if not fn.exists() or v<json.loads(fn.read_text())['decimal']:
  cert=dict(exact=str(up),decimal=v,rows=[[rec[i][0],rec[i][1],rec[i][2].tolist(),int(ys[i])] for i in ind]);fn.write_text(json.dumps(cert,separators=(',',':')))
 return v
H=lp();add(H,rows);H.run();sol=H.getSolution();Y0=-np.array(sol.row_dual);best=export(Y0);print('combined',N,len(rows),best,flush=True)
