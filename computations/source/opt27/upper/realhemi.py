import os,sys,json,time,ctypes
from pathlib import Path
from itertools import combinations
from fractions import Fraction
from types import SimpleNamespace
import numpy as np
from scipy.optimize._highspy._core import _Highs
from scipy.sparse import csr_matrix
start=time.monotonic();root=Path(__file__).resolve().parents[2];work=Path(__file__).resolve().parent;data=root/'opt27/bulk'; base=root/'opt27/real';lib=ctypes.CDLL(str(root/'opt26/fuse/angles.so')).angles;ip=lambda x:x.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];D=[];rng=np.random.default_rng(6104);N=684;scale=4*10**10;Y=10**11;den=4*128*56**2;snap=np.load(base/'snapE.npz');x0=np.r_[snap['x'],0.];rec=[];rows=[];O=np.zeros(N+1,dtype='int64');tag=os.environ.get('TAG','real');goal=float(sys.argv[1]) if len(sys.argv)>1 else 6.12
for l in range(3):
 s=np.load(data/f'real{l}.npz');d=SimpleNamespace(l=l,n=int(s['n']),rr=s['rr'],ids=s['ids'],den=s['den'],wd=s['weight'],grid=s['grid']);d.i,d.j=np.triu_indices(d.n,1);d.m=len(d.rr);d.ids[d.ids<0]=N;d.mul=np.where(d.den>0,4//np.maximum(d.den,1),0);d.labels=np.fromfile(data/f'real{l}.bin',dtype='u1').reshape(-1,d.n);d.diag=snap[f'd{l}'];d.pool=set();D.append(d)
d=D[-1];np.add.at(O,d.ids,d.wd*d.mul);obj=O[:-1]/den;print('action',obj@x0[:-1]*np.pi**2,flush=True)
def newlp():
 h=_Highs()
 for k,v in [('log_to_console',False),('threads',1),('presolve','off'),('dual_feasibility_tolerance',1e-8),('primal_feasibility_tolerance',1e-8)]:h.setOptionValue(k,v)
 h.addVars(N,np.full(N,-1.),np.full(N,1.));h.changeColsCost(N,np.arange(N,dtype=np.int32),-obj);return h
def add(lp,arr):
 if not len(arr):return
 a=csr_matrix(np.array(arr)/scale);lp.addRows(len(arr),np.full(len(arr),-np.inf),np.ones(len(arr)),a.nnz,a.indptr,a.indices,a.data)
def batch(d,idx,x,seed,ntry,spectral=False):
 z=np.zeros((len(idx),d.n,2),np.int32);r=d.rr[idx].copy();w=np.ascontiguousarray(x[d.ids]*d.mul/4);ini=None
 if spectral:
  h=np.zeros((len(idx),d.n,d.n),complex);h[:,d.i,d.j]=.5j*w[r];h+=h.conj().swapaxes(1,2);a=1/np.sqrt(d.diag[idx]);h*=a[:,None,:]*a[:,:,None];vs,vec=np.linalg.eigh(h);ini=np.ascontiguousarray(vec[:,:,0]);
 lib(len(idx),d.n,ip(r),ip(w),None if ini is None else ip(ini),ntry,30,seed,ip(z));a,b=np.moveaxis(z.astype(np.int64),2,0);det=a[:,d.i]*b[:,d.j]-a[:,d.j]*b[:,d.i];val=np.sum(w[r]*det,axis=1)/1e10;return z,val,det

def make(d,idx,z):
 r=d.rr[idx];a,b=np.moveaxis(z.astype(np.int64),2,0);de=(a[:,d.i]*b[:,d.j]-a[:,d.j]*b[:,d.i])*d.mul[r];A=np.zeros((len(idx),N+1),np.int64);np.add.at(A,(np.arange(len(idx))[:,None],d.ids[r]),de);rows.extend(A[:,:-1]);rec.extend((d.l,int(i),zz.copy()) for i,zz in zip(idx,z));d.pool.update(idx.tolist())
def export(sol):
 ys=np.maximum(0,np.round(-np.array(sol.row_dual)*Y)).astype('int64');ind=np.flatnonzero(ys);rem=np.array(O[:-1],dtype=object)*scale*Y
 for k in ind:rem-=int(ys[k])*rows[k].astype(object)*den
 up=Fraction(int(sum(ys)),Y)+Fraction(sum(abs(v) for v in rem),den*scale*Y);v=float(up)*np.pi**2;fp=work/(tag+'-upper.json');
 if not fp.exists() or v<json.loads(fp.read_text())['decimal']:
  zz=dict(grids=[d.grid.tolist() for d in D],exact=str(up),decimal=v,rows=[[rec[k][0],rec[k][1],D[rec[k][0]].labels[rec[k][1]].tolist(),rec[k][2].tolist(),int(ys[k])] for k in ind]);tmp=fp.with_suffix('.tmp');tmp.write_text(json.dumps(zz,separators=(',',':')));tmp.replace(fp)
 return v
prior=work/'real-upper.json'
if prior.exists():
 c=json.loads(prior.read_text());
 for lev,i,lab,z,ys in c['rows']:make(D[lev],np.array([i]),np.array([z],np.int32))
for d in D:
 p=work/f'phase_cache{d.l}.npz'
 if p.exists():ss=np.load(p);zs,vs=ss['z'],ss['v']
 else:
  zs=np.empty((d.m,d.n,2),dtype='int32');vs=np.empty(d.m)
  for ids in np.array_split(np.arange(d.m),1+d.m//390):
   zz,vv,_=batch(d,ids,x0,42,1,True);zs[ids],vs[ids]=zz,vv
  np.savez(p,z=zs,v=vs)
 ix=np.argsort(vs);s1=ix[-600:];s2=ix[np.linspace(max(0,d.m-10000),d.m-600,min(1400,d.m-600),dtype=int)];s3=rng.choice(ix[:max(200,d.m-7000)],500,replace=False);jj=np.unique(np.r_[s1,s2,s3]);make(d,jj,zs[jj]);print('stage',d.l,len(jj),'norm',vs.max(),np.quantile(vs,[.9,.99,.999]),time.monotonic()-start,flush=True)
from hemisphere import samples
for d in D:
 p=work/f'hemicache{d.l}.npz'
 if p.exists(): cc=np.load(p); jj,zz=cc['i'],cc['z']
 else: jj,zz=samples(d,D,work);np.savez(p,i=jj,z=zz)
 make(d,jj,zz);print('hemisphere constraints',d.l,len(jj),'unique',len(np.unique(jj)),flush=True)
h=newlp();add(h,rows);x=x0.copy();best=100
lim=.0015+.04*abs(x0[:-1]);idxn=np.arange(N,dtype=np.int32)
def trust(target):
 g=newlp();g.changeColsCost(N,idxn,np.zeros(N));g.addCol(1.,0,1e5,0,np.array([],dtype=np.int32),np.array([],float));
 for j,v in enumerate(lim):
  for si in (1.,-1.):g.addRow(-np.inf,si*x0[j],2,np.array([j,N],dtype=np.int32),np.array([si,-v]));
 g.addRow(target/np.pi**2,np.inf,N,idxn,obj);add(g,rows);return g
g=trust(goal)
for it in range(120):
 h.run();sol=h.getSolution();score=export(sol);print('it',it,'constraints',len(rows),'upper',score,'time',round(time.monotonic()-start,2),flush=True)
 if score<goal:break
 g.run();sg=g.getSolution();xf=np.asarray(sol.col_value);xx=np.asarray(sg.col_value[:-1]);typ=it%8
 if typ==7: x[:-1]=.90*x0[:-1]+.10*xf
 else:x[:-1]=xx
 act=[set() for d in D]
 for k in np.flatnonzero(np.asarray(sol.row_dual)<-1e-11): l,i,z=rec[k];act[l].add(i)
 ix0=len(rows)
 for d in D:
  pool=np.array(sorted(d.pool));jj=np.unique(np.r_[np.array(sorted(act[d.l]),int),rng.choice(pool,min(2500 if it%4==0 else 450,len(pool)),replace=False),rng.choice(d.m,2000 if it%4==0 else 600,replace=False)]);z=np.empty((len(jj),d.n,2),np.int32);v=np.empty(len(jj));
  for bb in np.array_split(np.arange(len(jj)),1+len(jj)//640):z[bb],v[bb],_=batch(d,jj[bb],x,97+it,3)
  hi=np.flatnonzero(v>1.00001);
  if len(hi)>220: s=hi[np.argsort(v[hi])]; hi=np.r_[s[-130:],rng.choice(s[:-130],90,replace=False)]
  make(d,jj[hi],z[hi]);
 add(h,rows[ix0:]);add(g,rows[ix0:]);
 if len(rows)>11500:
  keep=np.flatnonzero((np.asarray(sol.row_dual)<-1e-12)|(np.asarray(sg.row_dual[-ix0:])<-1e-12));keep=np.unique(np.r_[keep,np.arange(ix0,len(rows)),rng.choice(ix0,1000,replace=False)]);rows=[rows[k] for k in keep];rec=[rec[k] for k in keep];h=newlp();add(h,rows);g=trust(goal)
