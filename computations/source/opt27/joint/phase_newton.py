import os,time,sys,json,ctypes
import numpy as np
from scipy.sparse import csr_matrix,vstack,diags,eye,csc_matrix
from pathlib import Path
from types import SimpleNamespace
here=Path(__file__).resolve().parent;root=here.parents[1]/'opt26'/'fuse';sys.path.insert(0,str(root.parent/'rank'/'deps'));import clarabel
N=368;start=time.monotonic();ds=[];seed=np.load(here/'mix.npz');bestx=np.r_[seed['x'],np.zeros(56)];best=seed['area'];x=bestx.copy()
lib=ctypes.CDLL(str(root/'angles.so')).angles;ip=lambda x:x.ctypes.data_as(ctypes.c_void_p);lib.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_void_p]
for i in range(3):
 f=np.load(root/f'data{i}.npz');d=SimpleNamespace(**dict(f));d.level=i;d.n=int(d.n);d.m=len(d.rr);d.ids[d.ids<0]=N;d.mu=np.where(d.den,1./np.maximum(1,d.den),0);d.mus=d.mu[d.rr];d.cols=d.ids[d.rr];d.j,d.k=np.triu_indices(d.n,1);d.init=np.zeros((d.m,d.n,2),dtype=float);d.diag=seed[f'd{i}'];ds.append(d)
d=ds[-1];o=np.zeros(N+1);np.add.at(o,d.ids,d.mu*d.weight);obj=o[:-1]*np.pi**2/(128*d.n**2)
import bisect
sys.path.insert(0,str(root/'oriented'));from weights import geometric_weights,key
z=json.loads((root/'oriented'/'joint_fixed-L2.json').read_text());g=z['grid'];n=56;lab=[bisect.bisect_right(g,4*n-abs(8*i-4))-1 for i in range(n)];keys={k:i for i,k in enumerate(sorted(geometric_weights(n,g)[0]))};ids=[];mu=[]
for i,j in zip(*np.triu_indices(57,1)):
 if j==n:ids.append(312+i);mu.append(1.)
 else:
  v=keys[key(n,j-i,lab[i],lab[j],len(g)-1)];ids.append(d.ids[v]);mu.append(d.mu[v]);
q=SimpleNamespace(level=3,n=57,m=1);q.ids=np.asarray(ids);q.mu=np.asarray(mu);q.rr=np.arange(len(ids),dtype='int16')[None,:];q.cols=q.ids[q.rr];q.mus=q.mu[q.rr];q.j,q.k=np.triu_indices(q.n,1);q.init=np.zeros((1,q.n,2));q.diag=np.full((1,q.n),1/q.n);ds.append(q);sig=np.ones(56);sig[0]=-1;obj[312:]=-sig*np.pi**2/112
try: cnow=json.loads((here/'cert4'/'sectors.json').read_text()); bestx[312:]=-.05*np.array(cnow['c'])/cnow['Q'];x=bestx.copy()
except FileNotFoundError:pass

def convert(d,ix,db):
 a=np.zeros((len(ix),N+1));np.add.at(a,(np.arange(len(ix))[:,None],d.cols[ix]),db*d.mus[ix]);return a[:,:-1]
cuts=[]
for file in [here.parent/'upper'/'upper368.json',root/'deliverable'/'upper368.json',here/'dual_bound.json']:
 for lev,ix,v,y in json.loads(file.read_text())['rows']:
  d=ds[lev];v=np.array(v)/1e5;dif=v[d.j,0]*v[d.k,1]-v[d.j,1]*v[d.k,0];cuts.append(csr_matrix(convert(d,[ix],dif[None,:])))
C=vstack(cuts,format='csr');params=clarabel.DefaultSettings();params.verbose=False;params.max_threads=1;params.tol_feas=2e-9;params.tol_gap_rel=2e-9;params.tol_gap_abs=2e-9
HESS=float(os.getenv('HESS','1'));rad=.0008; I=eye(N,format='csr');pen=float(os.getenv('PEN','.4'))
for it in range(60):
 mx=0;stack=[];bvec=[];cones=[];found=[];c2=0
 for d in ds:
  w=np.r_[x,0][d.ids]*d.mu
  if it==0:
   H=np.zeros((d.m,d.n,d.n),dtype=complex);H[:,d.j,d.k]=1j*w[d.rr]/2;H+=H.conj().transpose(0,2,1);ii=np.arange(d.n);H[:,ii,ii]=d.diag;_,U=np.linalg.eigh(H);d.init=np.ascontiguousarray(U[:,:,0]).view('float64').reshape(d.m,d.n,2)
  out=np.zeros((d.m,d.n,2),dtype='int32');lib(d.m,d.n,ip(d.rr),ip(w),ip(d.init),(7 if it%5==0 else 3) if d.level<3 else 60,100,7648+it,ip(out));d.init=out.astype(float)
  tt=np.arctan2(d.init[:,:,1],d.init[:,:,0]);dt=tt[:,d.k]-tt[:,d.j];sn=np.sin(dt);va=np.sum(w[d.rr]*sn,axis=1);mx=max(mx,va.max());ix=np.flatnonzero(va>.9991);A=convert(d,ix,sn[ix]);found.extend(A)
  hx=np.flatnonzero(va>.9995) if it>0 else np.flatnonzero(va>.9975)
  for h in hx:
   nn=d.n;src=d.cols[h];rr=np.unique(src[src<N]);lu=np.full(N+1,len(rr));lu[rr]=np.arange(len(rr));sl=lu[src];l=w[d.rr[h]]*sn[h];L=np.zeros((nn,nn));L[d.j,d.k]=-l;L+=L.T.copy();L[np.diag_indices(nn)]=-L.sum(1);ev,V=np.linalg.eigh(L);ok=ev>max(3e-7,ev[-1]*2e-5)
   if not ok.any():continue
   R=np.zeros((nn,len(rr)+1));s=np.cos(dt[h])*d.mus[h];np.add.at(R,(d.j,sl),-s);np.add.at(R,(d.k,sl),s)
   K=((V[:,ok].T@R[:,:-1])/np.sqrt(ev[ok])[:,None]);grad=np.bincount(sl,weights=sn[h]*d.mus[h],minlength=len(rr)+1)[:-1];hblock=np.vstack([grad,-grad,-np.sqrt(2*HESS)*K]);hh=hblock.shape[0];ss=csr_matrix((hblock.ravel(),np.tile(rr,hh),np.arange(hh+1)*len(rr)),shape=(hh,N));stack.append(ss);bvec.append(np.r_[2-va[h],va[h],np.zeros(hh-2)]);cones.append(clarabel.SecondOrderConeT(hh));c2+=1
 C=vstack([C,csr_matrix(np.array(found))],format='csr');score=obj@x/mx
 if score>best+1e-10:
  best=score;bestx=x/mx;np.savez(here/'phase_newton.npz',x=bestx,area=best)
 print(it,'true approx',score,'best',best,'norm',mx,'objective',obj@x,'hessrows',c2,'linear',C.shape[0],'seconds',time.monotonic()-start,flush=True)
 radius=rad*(1.+np.abs(x)*20);lin=vstack([C,I,-I],format='csr');r0=np.r_[1-C@x,radius,radius];nlin=len(r0);allm=vstack([lin,*stack],format='csc');rhs=np.concatenate([r0,*bvec]);cs=[clarabel.NonnegativeConeT(nlin),*cones]
 sol=clarabel.DefaultSolver(diags([pen]*N,format='csc'),-obj,allm,rhs,cs,params).solve();dx=np.array(sol.x)
 if sol.status not in [clarabel.SolverStatus.Solved,clarabel.SolverStatus.AlmostSolved]:print('OPT status',sol.status,flush=True)
 if it%3==2:
  zz=np.asarray(sol.z)[:C.shape[0]];scale=np.maximum(C@x,C@bestx);keep=np.union1d(np.flatnonzero(zz>1e-7),np.argsort(scale)[-800:]);C=C[keep].tocsr()
 if score<best-.0015:x=.65*(x+dx)+.35*bestx
 else:x+=.78*dx
