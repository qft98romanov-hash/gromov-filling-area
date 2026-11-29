import os,sys,json,time,ctypes
from pathlib import Path
from itertools import combinations
from fractions import Fraction
from types import SimpleNamespace
import numpy as np
from scipy.optimize._highspy._core import _Highs
from scipy.sparse import csr_matrix
start=time.monotonic();root=Path(__file__).resolve().parents[2];work=Path(__file__).resolve().parent;data=root/'opt27/bulk'; base=root/'opt27/real';lib=ctypes.CDLL(str(root/'opt26/fuse/angles.so')).angles;ip=lambda x:x.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p];D=[];rng=np.random.default_rng(6104);N=747;scale=4*10**10;Y=10**11;den=4*128*56**2;snap=np.load(data/'fine-seed.npz');x0=np.r_[snap['x'],0.];rec=[];rows=[];O=np.zeros(N+1,dtype='int64');tag=os.environ.get('TAG','real');goal=float(sys.argv[1]) if len(sys.argv)>1 else 6.12
import re,gc as gcmod
def jhead(p):
 with open(p) as f:t=f.read(1800)
 m=re.search(r'"decimal":([0-9.]+)',t);return ((float(m[1]),('"extra_cap":true' in t)) if m else (100.,False))
class Pack:
 def __init__(self):self.k=[];self.v=[]
 def extend(self,arr):
  for row in arr:
   k=np.flatnonzero(row).astype('uint16');self.k.append(k);self.v.append(row[k])
 def __len__(self):return len(self.k)
 def __getitem__(self,k):
  if isinstance(k,slice):return [self[i] for i in range(*k.indices(len(self)))]
  r=np.zeros(N,dtype='int64');r[self.k[k]]=self.v[k];return r
rows=Pack()
def trim():gcmod.collect();ctypes.CDLL(None).malloc_trim(0)
for l in range(3):
 s=np.load(data/f'fine{l}.npz');d=SimpleNamespace(l=l,n=int(s['n']),rr=s['rr'],ids=s['ids'],den=s['den'],wd=s['weight'],grid=s['grid']);d.i,d.j=np.triu_indices(d.n,1);d.m=len(d.rr);d.ids[d.ids<0]=N;d.mul=np.where(d.den>0,4//np.maximum(d.den,1),0);d.labels=np.fromfile(data/f'fine{l}.bin',dtype='u1').reshape(-1,d.n);d.diag=snap[f'd{l}'];d.pool=set();D.append(d)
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
 if not fp.exists() or v<jhead(fp)[0]:
  zz=dict(grids=[d.grid.tolist() for d in D[:3]],exact=str(up),decimal=v)
  if N==740:zz['extra_cap']=True
  tmp=fp.with_suffix('.tmp')
  with open(tmp,'w') as fout:
   fout.write(json.dumps(zz,separators=(',',':'))[:-1]+',"rows":[')
   for h,k in enumerate(ind):
    l,i,vec=rec[k];rr=[l,i,D[l].labels[i].tolist(),vec.tolist(),int(ys[k])]
    fout.write((',' if h else '')+json.dumps(rr,separators=(',',':')))
   fout.write(']}')
  tmp.replace(fp)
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
scan=ctypes.CDLL(str(work/'separate.so')).scanscores
scan.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*4
for d in D[:3]:
 d.cache=np.load(work/f'phase_cache{d.l}.npz')['z'];assert d.rr.dtype==np.uint16
parent=np.load(work/'fine-parent.npy');old_cache=D[0].cache;D[0].cache=np.ascontiguousarray(old_cache[np.maximum(parent,0)]);del old_cache
src=sorted([(jhead(f)[0],f) for f in work.glob('*-upper.json') if not jhead(f)[1] and not f.name.startswith('fine747')]);
files=sorted([(jhead(f)[0],f) for f in work.glob('fine747*-upper.json')]);transfer=not files
if transfer:files=src
z=json.loads(files[0][1].read_text())
fine=defaultdict(list)
for j,k in enumerate(parent):
 if k>=0:fine[int(k)].append(j)
for l,i,lab,a,y in z['rows']:
 if l or not transfer:weights0[raw(l,i,a)]+=float(y)/1e11;continue
 candidates=fine[i]
 if len(candidates)>5:candidates=[candidates[j] for j in np.round(np.linspace(0,len(candidates)-1,5)).astype(int)]
 for j in candidates:weights0[raw(0,j,a)]+=float(y)/(1e11*len(candidates))
del z,fine;trim()
print('seed',files[:2],len(rec),flush=True)
wt=np.array(weights0);trial=x0.copy();hist=np.array([],int);new=np.array([],int);rng=np.random.default_rng(29)
for it in range(80):
 # Keeping the exact dual mixture for each profile preserves the previous upper bound.
 groups=defaultdict(list)
 for k in np.flatnonzero(wt>1e-15):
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
 np.save(work/(tag+'-hint.npy'),sol.x)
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
 hist=np.unique(np.r_[hist,np.asarray(detached,int)]);del AA,A;trim()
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
  # Exhaustively screen every profile against one stored rank-two configuration.
  capped=np.empty(d.m);weights=np.ascontiguousarray(xp[d.ids]*d.mul/4);scan(d.n,d.m,ip(d.rr),ip(d.cache),ip(weights),ip(capped))
  inspected=np.argsort(capped)[-430:];loc=d.rr[inspected].copy();ini=np.ascontiguousarray(d.cache[inspected],dtype='double');zz=np.zeros((len(inspected),d.n,2),np.int32);lib(len(inspected),d.n,ip(loc),ip(weights),ip(ini),1,35,it+892,ip(zz))
  ok=np.flatnonzero(capped[inspected]>1.00004)
  for qi in ok[-130:]:new.add(raw(d.l,int(inspected[qi]),zz[qi]))
  d.cache[inspected]=zz
  pp=np.array(sorted(d.pool));act=np.unique(np.r_[[rec[k][1] for k in idx],rng.choice(pp,min(350,len(pp)),replace=False),rng.choice(d.m,2300,replace=False)]).astype(int);samples=np.empty((len(act),d.n,2),np.int32);vals=np.empty(len(act));
  for si in np.array_split(np.arange(len(act)),1+len(act)//400):samples[si],vals[si],_=batch(d,act[si],xc,127+it,3)
  ids=np.flatnonzero(vals>1.00008);ids=ids[np.argsort(vals[ids])[-120:]]
  for i in ids:new.add(raw(d.l,int(act[i]),samples[i]))
 new=np.array(list(new),int);wt=np.pad(wt,(0,len(rec)-len(wt)))
