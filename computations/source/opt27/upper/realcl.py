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
from scipy import sparse
sys.path.insert(0,str(root/'opt26/rank/deps'));import clarabel
par=clarabel.DefaultSettings();par.verbose=False;par.max_threads=1;par.tol_feas=1e-8;par.tol_gap_abs=2e-8;par.max_iter=90
for it in range(60):
 At=sparse.csr_matrix(np.asarray(rows)/scale);A=sparse.vstack([At,sparse.eye(N),-sparse.eye(N)],format='csc');p=sparse.csc_matrix((N,N));z=clarabel.DefaultSolver(p,-obj,A,np.ones(A.shape[0]),[clarabel.NonnegativeConeT(A.shape[0])],par).solve();y=np.asarray(z.z[:len(rows)]);sol=SimpleNamespace(row_dual=-y);val=export(sol);print('round',it,'n',len(rows),'upper',val,'raw',-z.obj_val*np.pi**2,'status',z.status,'time',time.monotonic()-start,flush=True)
 if val<goal:break
 xx=np.asarray(z.x);xp=np.r_[xx,0];t=.20 if it%5 else .05
 if it%5==1:t=.75
 xc=t*xp+(1-t)*x0
 act=[set() for d in D]
 for i in np.flatnonzero(y>1e-7):l,ix,_=rec[i];act[l].add(ix)
 old_n=len(rows)
 for d in D:
  pp=np.array(sorted(d.pool),int); jj=np.unique(np.r_[list(act[d.l]),rng.choice(pp,min(550,len(pp)),replace=False),rng.choice(d.m,900,replace=False)]).astype(int);zs=np.empty((len(jj),d.n,2),np.int32);vs=np.empty(len(jj))
  for ix in np.array_split(np.arange(len(jj)),1+len(jj)//460):zs[ix],vs[ix],_=batch(d,jj[ix],xc,it+65,3)
  hi=np.flatnonzero(vs>1.00001);order=hi[np.argsort(vs[hi])];
  if len(order)>220:order=np.unique(np.r_[order[-130:],rng.choice(order[:-130],90,replace=False)])
  make(d,jj[order],zs[order])
 if len(rows)>10000:
  keep=np.unique(np.r_[np.flatnonzero(y>1e-9),np.arange(old_n,len(rows)),rng.choice(old_n,min(1200,old_n),replace=False)]);rows=[rows[k] for k in keep];rec=[rec[k] for k in keep]
