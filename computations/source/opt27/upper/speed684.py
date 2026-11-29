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
from collections import defaultdict
from scipy import sparse
from fast_lp import solve
import math
seen={}; weights0=[]
def raw(l,ix,z):
 z=np.asarray(z,dtype='int32');k=(l,ix,z.tobytes());i=seen.get(k)
 if i is None:
  i=seen[k]=len(rec);make(D[l],np.array([ix]),z[None,:,:]);weights0.append(0.)
 return i
files=[]
for file in work.glob('*-upper.json'):
 z=json.loads(file.read_text());s=z.get('extra_cap',False)
 if s==(N==740):files.append((z['decimal'],file))
files.sort();w0=None
for j,(_,fil) in enumerate(files[:2]):
 z=json.loads(fil.read_text());
 for l,ix,label,a,y in z['rows']:
  if not j or y>100:ind=raw(l,ix,a)
  if not j:weights0[ind]+=y/1e11
cross=[]
for fil in work.glob('*-upper.json'):
 c=json.loads(fil.read_text())
 if c.get('extra_cap',False):cross.append((c['decimal'],fil))
xc0=json.loads(min(cross)[1].read_text())
for l,i,labels,a,y in xc0['rows']:
 if y<120:continue
 if l==3:l,i,a=2,0,a[:56]
 raw(l,i,a)
print('seed',files[:2],len(rec),flush=True)
wt=np.array(weights0);trial=x0.copy();hist=np.array([],int);new=np.array([],int);rng=np.random.default_rng(29)
for it in range(80):
 # Keeping the exact dual mixture for each profile preserves the previous upper bound.
 groups=defaultdict(list)
 for k in np.flatnonzero(wt>0):
  l,i,_=rec[k];groups[(l,i)].append(k)
 A=[];parts=[]
 for (l,i),ind in groups.items():
  ind=np.array(ind);mass=wt[ind];rel=mass/sum(mass);ax=rel@np.asarray([rows[k] for k in ind],dtype='double')/scale;A.append(ax);parts.append((ind,rel))
 th=1e-7;pos=np.flatnonzero(wt>th);top=pos[np.argsort(wt[pos])[-2100:]];pers=np.unique(np.r_[new,top,hist])
 for k in pers:A.append(rows[k]/scale)
 AA=sparse.csr_matrix(np.asarray(A));wy=np.array([sum(wt[ind]) for ind,rr in parts]+[0.]*len(pers));sol=solve(AA,obj,iterations=38,verbose=False,start_x=(x0[:-1] if it==0 else xp[:-1]),start_y=wy);yp=sol.y[:len(A)];w2=np.zeros(len(rec));
 for y,(idx,ww) in zip(yp,parts):w2[idx]+=y*ww
 w2[pers]+=yp[len(parts):];last=wt;wt=w2
 # If limits are reached, even a loose LP solution yields a correct independent certificate.
 score=export(SimpleNamespace(row_dual=-wt));print(it,'bundle',len(A),'stored',len(rec),'profiles',len(parts),'oldbest',files[0][0],'exact',score,'p',obj@sol.x*np.pi**2,'sec',time.monotonic()-start,flush=True)
 if score<goal:break
 xp=np.r_[sol.x,0];factor=[1.,.60,.30,.80][it%4];xc=factor*xp+(1-factor)*x0;hist=pers[np.argsort(yp[len(parts):])[-260:]] if len(pers) else pers
 val=np.empty(len(rows))
 for k in range(0,len(rows),600):val[k:k+600]=np.asarray(rows[k:k+600])@sol.x/scale
 worst=np.argsort(val)[::-1]; gc=defaultdict(int); detached=[]
 for k in worst:
  if val[k]<=1.00002 or len(detached) >=420:break
  l,i,_=rec[k]
  if gc[(l,i)]>=3:continue
  gc[(l,i)]+=1;detached.append(k)
 hist=np.unique(np.r_[hist,np.asarray(detached,int)])
 new=set(); polar=np.array([],int)
 # The phase barycenter of a mutually close family gives another unit-disk witness.
 for (l,ix),atoms0 in groups.items():
  atoms0=[k for k in atoms0 if wt[k]>2e-7]
  if len(atoms0)<2:continue
  vv=np.asarray([rec[k][2] for k in atoms0],float)/1e5;vv=vv[:,:,0]+1j*vv[:,:,1];n=vv.shape[1];yy=wt[atoms0];active=np.ones(len(yy),bool)
  for j in range(4):
   if active.sum()<2:break
   k=np.argmax(np.where(active,yy,-1));cos=vv@vv[k].conj()/n;good=active&(np.abs(cos)>.73)
   active[good]=False
   if good.sum()<2:continue
   rot=vv[good]*np.exp(-1j*np.angle(cos[good]))[:,None];theta=np.angle(yy[good]@rot);v=np.trunc(1e5*np.column_stack([np.cos(theta),np.sin(theta)])).astype('int32');new.add(raw(l,ix,v))
 atoms=[[] for _ in D]
 for k in np.flatnonzero(wt>1e-7):atoms[rec[k][0]].append(k)
 for d in D:
  if d.l==3:
   cand=xc.copy();ii=np.array([0]);
   for q in range(16):
    if q:cand[684:740]=xc[684:740]+rng.normal(0,.04/(q+.05),56)
    vv,_,_=batch(d,ii,cand,908+q+it*29,6);new.add(raw(d.l,0,vv[0]));
  idx=atoms[d.l];ix=sorted(idx,key=lambda i:wt[i],reverse=True)[:190];
  if ix:
   cc=np.array([rec[i][1] for i in ix]);zz=np.array([rec[i][2] for i in ix],dtype='double');rr=d.rr[cc].copy(); ww=np.ascontiguousarray(xc[d.ids]*d.mul/4);out=np.zeros((len(ix),d.n,2),np.int32);lib(len(ix),d.n,ip(rr),ip(ww),ip(zz),1,45,it,ip(out));op=np.arctan2(zz[:,:,1],zz[:,:,0]);delta=np.arctan2(out[:,:,1],out[:,:,0])-op;delta=np.angle(np.exp(1j*(delta-np.angle(np.mean(np.exp(1j*delta),axis=1))[:,None])))
   for step in ([.15,.65,1.] if it%5==0 else [.2,1.]):
    tt=op+step*delta;av=np.trunc(1e5*np.stack([np.cos(tt),np.sin(tt)],axis=2)).astype('int32');
    for ij,v in zip(cc,av):new.add(raw(d.l,int(ij),v))
  if d.l==3:continue
  pp=np.array(sorted(d.pool));act=np.unique(np.r_[[rec[k][1] for k in idx],rng.choice(pp,min(350,len(pp)),replace=False),rng.choice(d.m,2300,replace=False)]).astype(int);samples=np.empty((len(act),d.n,2),np.int32);vals=np.empty(len(act));
  for si in np.array_split(np.arange(len(act)),1+len(act)//400):samples[si],vals[si],_=batch(d,act[si],xc,127+it,3)
  ids=np.flatnonzero(vals>1.00008);ids=ids[np.argsort(vals[ids])[-120:]]
  for i in ids:new.add(raw(d.l,int(act[i]),samples[i]))
 new=np.array(list(new),int);wt=np.pad(wt,(0,len(rec)-len(wt)))
