import os,sys,json,time,ctypes
from pathlib import Path
from itertools import combinations
from fractions import Fraction
from types import SimpleNamespace
import numpy as np
from scipy.optimize._highspy._core import _Highs
from scipy.sparse import csr_matrix
start=time.monotonic();root=Path(__file__).resolve().parents[2];work=Path(__file__).resolve().parent;data=root/'opt27/bulk'; base=root/'opt27/real';lib=ctypes.CDLL(str(root/'opt26/fuse/angles.so')).angles;ip=lambda x:x.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];D=[];rng=np.random.default_rng(6104);N=740;scale=4*10**10;Y=10**11;den=4*128*56**2;snap=np.load(base/'snapE.npz');x0=np.r_[snap['x'],np.zeros(57)];rec=[];rows=[];O=np.zeros(N+1,dtype='int64');tag=os.environ.get('TAG','real');goal=float(sys.argv[1]) if len(sys.argv)>1 else 6.12
for l in range(3):
 s=np.load(data/f'real{l}.npz');d=SimpleNamespace(l=l,n=int(s['n']),rr=s['rr'],ids=s['ids'],den=s['den'],wd=s['weight'],grid=s['grid']);d.i,d.j=np.triu_indices(d.n,1);d.m=len(d.rr);d.ids[d.ids<0]=N;d.mul=np.where(d.den>0,4//np.maximum(d.den,1),0);d.labels=np.fromfile(data/f'real{l}.bin',dtype='u1').reshape(-1,d.n);d.diag=snap[f'd{l}'];d.pool=set();D.append(d)
d=D[-1];np.add.at(O,d.ids,d.wd*d.mul);sg=np.ones(56,dtype='int64');sg[0]=-1;O[684:740]=-sg*(den//112)
sys.path.insert(0,str(root/'opt26/fuse/oriented'));from weights import geometric_weights,key
keys={k:i for i,k in enumerate(sorted(geometric_weights(56,d.grid.tolist())[0]))};ls=(np.searchsorted(d.grid,224-abs(8*np.arange(56)-4),side='right')-1).tolist();pairs=[keys[key(56,j-i,ls[i],ls[j],len(d.grid)-1)] if j<56 else len(keys)+i for i,j in combinations(range(57),2)];cap=SimpleNamespace(l=3,n=57,m=1,rr=np.array([pairs],np.uint16),ids=np.r_[d.ids,np.arange(684,740)],mul=np.r_[d.mul,np.full(56,4)],labels=np.array([ls],dtype='uint8'),pool=set());cap.i,cap.j=np.triu_indices(57,1);D.append(cap)
obj=O[:-1]/den;print('action',obj@x0[:-1]*np.pi**2,flush=True)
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
  zz=dict(extra_cap=True,grids=[d.grid.tolist() for d in D[:3]],exact=str(up),decimal=v,rows=[[rec[k][0],rec[k][1],D[rec[k][0]].labels[rec[k][1]].tolist(),rec[k][2].tolist(),int(ys[k])] for k in ind]);tmp=fp.with_suffix('.tmp');tmp.write_text(json.dumps(zz,separators=(',',':')));tmp.replace(fp)
 return v
files=[p for p in work.glob('*-upper.json') if 'rows' in json.loads(p.read_text())];files.sort(key=lambda p:json.loads(p.read_text())['decimal']);visited=set()
for fp in files[:3]:
 z=json.loads(fp.read_text())
 for l,i,lab,zz,y in z['rows']:
  if y<80:continue
  za=np.array(zz,np.int32); k=(l,i,za.tobytes());
  if k in visited:continue
  visited.add(k);make(D[l],np.array([i]),za[None,:,:])
ix=np.zeros(1,dtype=int);vv=np.zeros((1,57,2),np.int32);vv[0,:56,0]=-100000*sg;vv[0,56,1]=100000;make(cap,ix,vv)
for q in range(120):
 trial=x0.copy();trial[684:740]=rng.normal(0,10**rng.uniform(-4.3,-1),56);zz,_,_=batch(cap,ix,trial,8+q,6);make(cap,ix,zz)
print('seed',len(rows),'rows',flush=True)
from scipy import sparse
from interior_lp import solve
for it in range(85):
 At=sparse.csr_matrix(np.asarray(rows)/scale); z=solve(At,obj,iterations=30,verbose=(it==0));y=z.y[:len(rows)];val=export(SimpleNamespace(row_dual=-y));print('iteration',it,'tests',len(rows),'upper',val,'raw',(obj@z.x)*np.pi**2,'time',time.monotonic()-start,flush=True)
 if val<goal:break
 xx=np.asarray(z.x);xp=np.r_[xx,0];t=.37 if it%5 else .12
 if it%5==1:t=.75
 xc=t*xp+(1-t)*x0
 act=[set() for d in D]
 for i in np.flatnonzero(y>1e-7):l,ix,_=rec[i];act[l].add(ix)
 old_n=len(rows)
 for d in D:
  pp=np.array(sorted(d.pool),int); jj=np.unique(np.r_[list(act[d.l]),rng.choice(pp,min(550,len(pp)),replace=False),rng.choice(d.m,min(900,d.m),replace=False)]).astype(int);zs=np.empty((len(jj),d.n,2),np.int32);vs=np.empty(len(jj))
  for ix in np.array_split(np.arange(len(jj)),1+len(jj)//460):zs[ix],vs[ix],_=batch(d,jj[ix],xc,it+65,3)
  hi=np.flatnonzero(vs>1.00001);order=hi[np.argsort(vs[hi])];
  if len(order)>220:order=np.unique(np.r_[order[-130:],rng.choice(order[:-130],90,replace=False)])
  make(d,jj[order],zs[order])
 for jj in range(20):
  test=xc.copy();test[684:740]+=rng.normal(0,10**rng.uniform(-4.3,-1.3),56);z,_,_=batch(cap,np.zeros(1,int),test,60*it+jj,8);make(cap,np.zeros(1,int),z)
 # Generate new phase tests from each actual positive dual atom.
 for d in D:
  kk=[i for i in np.flatnonzero(y>4e-8) if rec[i][0]==d.l];
  if len(kk)>350: kk=sorted(kk,key=lambda k:y[k],reverse=True)[:350]
  if not kk:continue
  ii=np.array([rec[k][1] for k in kk],int);init=np.ascontiguousarray([rec[k][2] for k in kk],dtype='double');rr=d.rr[ii].copy();oldph=np.arctan2(init[:,:,1],init[:,:,0]);
  for theta in ([.28,.95] if it%5==0 else [.70]):
   test=theta*xp+(1-theta)*x0;w=np.ascontiguousarray(test[d.ids]*d.mul/4);zz=np.zeros((len(kk),d.n,2),np.int32);lib(len(kk),d.n,ip(rr),ip(w),ip(init),1,50,it,ip(zz));ph=np.arctan2(zz[:,:,1],zz[:,:,0]);motion=ph-oldph;motion=np.angle(np.exp(1j*(motion-np.angle(np.mean(np.exp(1j*motion),axis=1))[:,None])))
   for mag in ([.03,.18,.65] if it%5==0 else [.15,1.]):
    tt=oldph+mag*motion;v=np.trunc(1e5*np.stack([np.cos(tt),np.sin(tt)],axis=2)).astype('int32');make(d,ii,v)
 if len(rows)>4200:
  keep=np.unique(np.r_[np.flatnonzero(y>2e-8),np.arange(old_n,len(rows)),rng.choice(old_n,min(400,old_n),replace=False)]);rows=[rows[k] for k in keep];rec=[rec[k] for k in keep]
