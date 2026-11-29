import math,json,sys,time,ctypes
import numpy as np
from pathlib import Path
from scipy.optimize import linprog
from itertools import combinations
from fractions import Fraction as F
root=Path(__file__).resolve().parent; parent=json.loads(Path((root/'parent-path.txt').read_text()).read_text());z=np.load(root/'data112.npz');seed=np.load(root/'prepared112-1.npz'); w,rr,fr,ix=z['w'],z['rr'].astype('int16'),z['free'],z['ids'];M=len(rr);n=112;k=len(fr);K=k+1;N=128*n*n;T=parent['T']; vp=[0 if v<0 else parent['p'][v] for v in ix];base=np.array(vp)/(2*T); ids=np.full(len(ix),k);ids[fr]=np.arange(k);slt=ids[rr];obj=np.r_[w[fr],w@base]/N; exact_obj=[F(int(w[i]),N) for i in fr]+[F(sum(int(q)*p for q,p in zip(w,vp)),2*T*N)];assert abs(float(exact_obj[-1])-obj[-1])<1e-12
lib=ctypes.CDLL(str(root.parents[1]/'opt26'/'fuse'/'angles.so')).angles;ip=lambda x:x.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];a,b=np.triu_indices(n,1);S=10**10;Q=10**10;basex=np.r_[seed['p'][fr],1.];x=basex.copy();rows=[];saves=[];best=100;tm=time.monotonic();rng=np.random.default_rng(521)
warm=json.loads((root/'upper112.json').read_text())
for ixp,vc,y in warm['rows']:
 ar=np.array(vc,dtype='int64'); vv=ar[a,0]*ar[b,1]-ar[b,0]*ar[a,1]; aa=np.zeros(K);np.add.at(aa,slt[ixp],vv/S);aa[-1]=np.sum(vv/S*base[rr[ixp]]);rows.append(aa);saves.append((ixp,ar.astype('int32')))
for i in range(100):
 arr=np.zeros((M,n,2),dtype=np.int32); weights=base*x[-1];weights[fr]=x[:-1];lib(M,n,ip(rr),ip(np.ascontiguousarray(weights)),None,7,55,1907+i,ip(arr));orig=arr.copy()
 for rot in [(1,0),(0,1),(-1,0),(0,-1)]:
  arr=orig.copy();arr[:,1::2,0]=rot[0]*orig[:,1::2,0]-rot[1]*orig[:,1::2,1];arr[:,1::2,1]=rot[1]*orig[:,1::2,0]+rot[0]*orig[:,1::2,1]
  V=arr.astype('int64');dx=V[:,a,0]*V[:,b,1]-V[:,b,0]*V[:,a,1]; aa=np.zeros((M,K));np.add.at(aa,(np.arange(M)[:,None],slt),dx/S);aa[:,-1]=np.sum((dx/S)*base[rr],axis=1);dist=aa@x;add=np.arange(M) if i<3 else np.flatnonzero(dist>(1.00000001 if rot==(1,0) else .98));rows.extend(aa[add]);saves.extend((int(m),arr[m].copy()) for m in add)

 AA=np.asarray(rows);r=linprog(-obj,A_ub=AA,b_ub=np.ones(len(rows)),bounds=[(-1,1)]*k+[(0,1)],method='highs',options={'threads':1,'dual_feasibility_tolerance':1e-9});assert r.success
 val=-r.fun*np.pi**2
 if val<best-1e-7:
  best=val; dual=np.maximum(0,np.rint(-r.ineqlin.marginals*Q)).astype('int64');use=np.flatnonzero(dual);res=[q for q in exact_obj];cs=[]
  for idx in use:
   mu=int(dual[idx]);code,v=saves[idx];di=v[a,0].astype('int64')*v[b,1]-v[b,0].astype('int64')*v[a,1]; raw=np.zeros(K,dtype=np.int64);np.add.at(raw,slt[code],di);pval=sum(int(u)*vp[j] for u,j in zip(di,rr[code]));
   for j in range(k):res[j]-=F(mu*int(raw[j]),Q*S)
   res[-1]-=F(mu*pval,Q*S*2*T);cs.append([code,v.tolist(),mu]);
  up=F(int(dual.sum()),Q)+sum(map(abs,res[:-1]))+max(res[-1],0);(root/'upper112b.json').write_text(json.dumps(dict(S=S,Q=Q,rows=cs,exact=str(up),value=float(up)*math.pi**2),separators=(',',':')))
 print(i,'rows',len(rows),'upper',val,'worst',dist.max(),'t',round(time.monotonic()-tm,1),flush=True)
 if best<6.0998:break
 if i%2==0:x=r.x
 else:
  lim=.005*min(5,1+i//12);rrr=linprog(-obj,A_ub=AA,b_ub=np.ones(len(rows)),bounds=list(zip(basex[:-1]-lim,basex[:-1]+lim))+[(.995,1.)],method='highs',options={'threads':1});assert rrr.success;x=rrr.x
  if i%5==1:x=.75*x+.25*basex
