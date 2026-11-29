import sys,json, numpy as np, time
from pathlib import Path
from types import SimpleNamespace
from scipy.sparse import csr_matrix, csc_matrix,eye,vstack,hstack,diags
BASE=Path('../../opt26/fuse').resolve(); sys.path.insert(0,str(BASE/'oriented'));sys.path.insert(0,str(Path('../../opt26/rank/deps').resolve()))
from geom import profiles,levels
from fractions import Fraction
from scipy.optimize._highspy._core import _Highs
import clarabel
P=BASE/'verified-primal-final';NEW=Path('.');nvar=0;ds=[];ns=[28,56];bs=[int(sys.argv[1]),int(sys.argv[2])];tag=sys.argv[3];frac=(sys.argv[4]=='freeze'); x0=[]; t0=time.monotonic();cov=1
for lev,(n,b) in enumerate(zip(ns,bs),1):
 z=json.loads((P/f'optimized-L{lev}.json').read_text());prev=json.loads((P/f'optimized-L{lev-1}.json').read_text());p0=np.array(z['p'],float)/z['T'];
 if b==2:
  data=np.load(BASE/f'data{lev}.npz');rr=data['rr'];w=data['weight'];_,_,I,N=levels(prev,n,z['grid'],b);inh=np.array([(i,-1 if j is None else j) for i,j in I]);new=np.array(N);d0=np.array(z['d'])/z['T']
 else:
  data=np.load(f'patterns{n}-{b}.npz');rr=data['rr'];w=data['w'];new=data['new'];inh=data['inh'];d0=np.load(f'diag{n}-{b}.npz')['d'];
 d0/=d0.sum(1)[:,None]; ids=np.zeros(len(p0),dtype=int)-1;mult=np.zeros(len(p0));ids[new]=np.arange(len(new))+nvar;mult[new]=1;nvar+=len(new);x0.extend(p0[new]);
 if lev>1:
  jj,kk=inh.T;m=kk>=0;ids[jj[m]]=oldids[kk[m]];mult[jj[m]]=oldmul[kk[m]]/2
 # W = p0 + map delta. If lambda scales every coefficient, afterwards do global rescaling.
 d=SimpleNamespace(n=n,rr=rr,wr=w,m=len(rr),p0=p0,ids=ids,mult=mult,diag=d0.copy(),z=z,inh=inh,new=new)
 d.j,d.k=np.triu_indices(n,1);ds.append(d);oldids,oldmul=ids,mult
 print(n,'variables',len(new),'patterns',len(rr),flush=True)
x0=np.zeros(nvar);origin=x0.copy();origval=Fraction(ds[-1].z['rho']);const=float(origval)*np.pi**2; O=np.bincount(ds[-1].ids+1,ds[-1].wr*ds[-1].mult,minlength=nvar+1)[1:]*(np.pi**2/(128*56**2));
for d in ds:
 d.map=d.ids[d.rr];d.mul=d.mult[d.rr];d.all=np.arange(d.m);d.enabled=d.all
print('O sum',sum(O), 'var',nvar,flush=True)
freeze=[]
if frac:
 from bisect import bisect_right
 from weights import key,geometric_weights
 d=ds[-1];grid=d.z['grid']; code={k:i for i,k in enumerate(sorted(geometric_weights(56,grid)[0]))};labs=[bisect_right(grid,224-abs(8*i-4))-1 for i in range(56)];patt=[code[key(56,j-i,labs[i],labs[j],len(grid)-1)] for i,j in zip(d.j,d.k)];freeze=np.unique(d.ids[patt]);freeze=freeze[freeze>=0];print('frozen',len(freeze),flush=True)
def getH(d,x,r):
 p=d.p0+np.r_[0.,x][d.ids+1]*d.mult;sq=1/np.sqrt(d.diag[r]);H=np.zeros((len(r),d.n,d.n),dtype=complex);H[:,d.j,d.k]=.5j*p[d.rr[r]]*sq[:,d.j]*sq[:,d.k];H+=H.conj().transpose(0,2,1);return H,sq

def check(d,x,r,vec=True):
 H,sq=getH(d,x,r)
 if not vec:return -np.linalg.eigvalsh(H)[:,0]
 e,v=np.linalg.eigh(H);e=-e[:,0];u=v[:,:,0]*sq; z=(u[:,d.j].conj()*u[:,d.k]).imag*d.mul[r];grad=np.zeros((len(r),nvar+1));np.add.at(grad,(np.arange(len(r))[:,None],d.map[r]+1),z);return e,grad[:,1:]

def evalall(d,x):return np.concatenate([check(d,x,r,False) for r in np.array_split(d.all,max(1,(d.m+700)//701))]);
seed=np.load(f'candidate-{sys.argv[6]}.npz');center=seed['raw'].copy();y=center.copy();best=-1;cuts=[];rhs=[];tag=sys.argv[3];stamp=time.monotonic();rg=float(sys.argv[5]);rng=np.random.default_rng(137)
for d in ds:
 d.diag=seed[f'd{ds.index(d)+1}'].copy() if False else d.diag
 d.last=np.ones(d.m)*100
# At one matrix the derivative is found from a feasible Hermitian Gram matrix (diagonal one).
def metric(d,x,idx):
 n=d.n;mat=(d.p0+np.r_[0.,x][d.ids+1]*d.mult)[d.rr[idx]];m=len(idx);ii=np.arange(n);H=np.zeros((m,n,n),dtype=complex);H[:,d.j,d.k]=.5j*mat;H+=H.conj().transpose(0,2,1);di=d.diag[idx].copy()+.006
 # ensure initial pd if large model change
 H[:,ii,ii]=di;err=np.linalg.eigvalsh(H)[:,0];di+=np.maximum(.0006-err,0)[:,None]
 for mu in [.0006,.00008,.000011,.0000015,.00000020,.000000026]:
  for rep in range(12):
   H[:,ii,ii]=di;V=np.linalg.inv(H);g=mu*V[:,ii,ii].real-1
   delta=np.linalg.solve(mu*abs(V)**2,g[:,:,None])[:,:,0];norm=np.sqrt(np.maximum(0,(g*delta).sum(1)/mu));di+=np.where(norm<.4,1.,1/(1+norm))[:,None]*delta
   if np.max(norm)<.02:break
 H[:,ii,ii]=di;V=np.linalg.inv(H);sc=1/np.sqrt(V[:,ii,ii].real);raw=-V[:,d.j,d.k].imag*sc[:,d.j]*sc[:,d.k];val=(raw*mat).sum(1);grad=np.zeros((m,nvar+1));np.add.at(grad,(np.arange(m)[:,None],d.map[idx]+1),raw*d.mul[idx]);err=np.linalg.eigvalsh(H)[:,0];di+=np.maximum(1e-11-err,0)[:,None];assert (val<di.sum(1)+1e-8).all();return val,grad[:,1:],di

def save(y,norm,area,dd):
 out=dict(area=area,norm=norm,raw=y,rawarea=const+O@y)
 for j,d in enumerate(ds):out[f'p{j+1}']=(d.p0+np.r_[0.,y][1+d.ids]*d.mult)/norm;out[f'd{j+1}']=dd[j]
 fn=Path(f'candidate-{tag}.npz');tmp=fn.with_suffix('.tmp.npz');np.savez(tmp,**out);tmp.replace(fn)
for it in range(130):
 allnorm=[];cgrad=[];crhs=[]
 for lid,d in enumerate(ds):
  uu=evalall(d,y)
  if not it:
   filename=Path(f'dopt{d.n}-w3.npy')
   if filename.exists():
    trial=np.load(filename);old=d.diag.copy();d.diag=trial;others=evalall(d,y);bad=others>uu;d.diag[bad]=old[bad];uu=np.minimum(uu,others)
  order=np.argsort(uu)[::-1];sel=order[:(160 if not it else 52)]
  if it%8==0:sel=np.unique(np.r_[sel,order[160:800:8],order[800:1800:25]])
  for subset in np.array_split(sel,max(1,len(sel)//80)):
   v,G,di=metric(d,y,subset);cost=di.sum(1); jj=cost<uu[subset];d.diag[subset[jj]]=di[jj]/cost[jj,None];uu[subset[jj]]=cost[jj]
   keep=v>0.995 if it==0 else v>0.998
   if it%8==0:keep|=v>0.99
   cgrad.extend(G[keep]);crhs.extend((1-v+G@y)[keep]);
  allnorm.append(uu)
 # eliminate old constraints strictly inactive in local center, when count rises.
 if len(rhs)>1800:
  Aa=np.array(cuts);bb=np.array(rhs);slack=bb-Aa@center;slack2=bb-Aa@y;sel=np.argsort(np.minimum(slack,slack2))[:1100];cuts=[cuts[i] for i in sel];rhs=[rhs[i] for i in sel]
 cuts.extend(cgrad);rhs.extend(crhs)
 if not it:
  baseu=[u.copy() for u in allnorm];based=[d.diag.copy() for d in ds];basearea=const+O@y;basex=y.copy()
 cur=const+O@y;total=max(1.,max(np.max(z) for z in allnorm));testarea=cur/total
 # For each interpolation parameter evaluate rigorously available upper estimate via convexity.
 tt=0;besttrial=-1;bestnorm=1
 for t in np.r_[0.,np.geomspace(.002,1,34)]:
  big=max(1.,max(np.max((1-t)*a+t*b) for a,b in zip(baseu,allnorm)));score=((1-t)*basearea+t*cur)/big
  if score>besttrial:besttrial=score;tt=t;bestnorm=big
 if besttrial>best+1e-11:
  t=tt;newu=[(1-t)*a+t*b for a,b in zip(baseu,allnorm)];newd=[((1-t)*a[:,None]*x+t*b[:,None]*d.diag)/z[:,None] for a,b,x,z,d in zip(baseu,allnorm,based,newu,ds)];best=besttrial;center=(1-t)*basex+t*y;save(center,bestnorm,best,newd);basex=center.copy();basearea=const+O@center;baseu=newu;based=newd
 print(it,'tested',round(testarea,9),'best',round(best,9),'raw',round(cur,7),'t',round(tt,5),'cuts',len(cuts),'time',round(time.monotonic()-stamp,1),flush=True)
 A=csr_matrix(np.asarray(cuts)); N=nvar+1;C=hstack([A,-np.ones((len(cuts),1))],format='csc');unit=.001; reg=rg if it<20 else rg*.4
 q=np.r_[-O,6.052]-reg*np.r_[center,0.]/unit;lo=np.r_[center-np.full(nvar,.002),0.]/unit;hi=np.r_[center+np.full(nvar,.002),.02]/unit
 if frac:lo[freeze]=0;hi[freeze]=0
 A=vstack([C,eye(N),-eye(N)],format='csc');bv=np.r_[np.array(rhs)/unit,hi,-lo];sett=clarabel.DefaultSettings();sett.verbose=False;sett.max_threads=1;sett.tol_gap_abs=1e-8;sett.tol_feas=1e-8;sett.max_iter=100
 ss=clarabel.DefaultSolver(eye(N,format='csc')*reg,q,A,bv,[clarabel.NonnegativeConeT(len(bv))],sett).solve();new=np.asarray(ss.x)[:-1]*unit;y=center+(new-center)*[1,.50,.15,.05][it%4]
