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
# Orient proximal iterations on the most constraining rows; each candidate receives full test before promotion.
act=[]
for d in ds:
 vals=evalall(d,x0);r=np.flatnonzero(vals>0.9999);act.append(set(r.tolist()));print('n',d.n,'active',len(r),'quantiles',np.quantile(vals,[0,.50,.9,.99,1]),flush=True)
# use additive cuts with optimized step-limited proximal QP
oldcuts=[]; rrhs=[]; known=set();best=const; center=x0.copy();y=x0.copy(); saved0=False
patht=NEW/f'candidate-{tag}.npz';
if patht.exists():
 saved=np.load(patht);center=saved['raw'];y=center.copy();best=float(saved['area']);print('resuming',best,flush=True);
for it in range(240):
 cur=const+O@y;maxnorm=1.; newct=0;
 for dd,d in enumerate(ds):
  vals=evalall(d,y);maxnorm=max(maxnorm,float(vals.max())); idx=np.argsort(vals)[::-1];thr=1.-(0.002 if it==0 else .00002) if frac else max(0.998,vals.max()-.001 if it==0 else max(1.,vals.max())-.00008)
  idx=idx[vals[idx]>=thr][:180 if it==0 else 80];
  if it%5==0: idx=np.unique(np.r_[idx,np.argsort(vals)[-220::8]])
  if len(idx)==0:continue
  v,grad=check(d,y,idx); 
  for r,g,ev in zip(idx,grad,v):
   key=(dd,int(r),np.round(y*1e11).tobytes());
   if key in known:continue
   known.add(key);oldcuts.append(g);rrhs.append(1-ev+g@y);newct+=1
 score=cur/maxnorm
 if score>best+1e-10 or not saved0:
  if score>=best-5e-9:
   best=max(best,score);center=y.copy();out=dict(area=score,norm=maxnorm,raw=y,rawarea=cur)
   for j,d in enumerate(ds):out[f'p{j+1}']=(d.p0+np.r_[0.,y][1+d.ids]*d.mult)/maxnorm;out[f'd{j+1}']=d.diag
   np.savez(patht,**out);saved0=True
 print(it,'score',f'{score:.9f}','best',f'{best:.9f}','delta',f'{cur-const:.7f}','norm',f'{maxnorm:.7f}','ncuts',len(oldcuts),'time',round(time.monotonic()-t0,1),flush=True)
 # relaxation includes a slack representing joint global rescaling, so slight violations can be useful
 A0=csr_matrix(np.array(oldcuts));N=nvar+1; C=hstack([A0,-np.ones((len(oldcuts),1))],format='csc'); hvec=np.array(rrhs)
 unit=1.e-3; reg=float(sys.argv[5]) if len(sys.argv)>5 else .02
 # scale optimization for CLARABEL to moderate magnitudes: deltas measured in units of .001
 q=np.r_[-O,6.06]; cp=np.r_[center,0.]/unit; q-=reg*cp
 lo=np.r_[np.full(nvar,-.05),0.]/unit; hi=np.r_[np.full(nvar,.05),.02]/unit
 if frac: lo[freeze]=0.;hi[freeze]=0.
 A=vstack([C,eye(N),-eye(N)],format='csc'); bv=np.r_[hvec/unit,hi,-lo]
 sett=clarabel.DefaultSettings();sett.verbose=False;sett.max_threads=1;sett.tol_gap_abs=2e-9;sett.tol_feas=1e-9;sett.max_iter=120
 so=clarabel.DefaultSolver(eye(N,format='csc')*reg,q,A,bv,[clarabel.NonnegativeConeT(len(bv))],sett).solve();
 nxt=np.array(so.x)[:-1]*unit
 if not np.isfinite(nxt).all():break
 y=.65*nxt+.35*center if it%3==0 else nxt
