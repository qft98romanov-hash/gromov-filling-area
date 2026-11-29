from pathlib import Path
import numpy as np,sys,time
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'opt26'/'rank'/'deps'));import clarabel
wd=Path(__file__).resolve().parent;s=np.load(wd/'band2.npz');g=s['grid'];labs=s['labs'];d=s['diag'];lookup=s['look'];w=s['w'];free=s['free'];p0=s['p'];n=labs.shape[1];M=len(labs);j,k=np.triu_indices(n,1);K=len(free);sl=np.full(len(p0),K);sl[free]=np.arange(K);op=w[free]*np.pi**2/(128*n*n);base=w@p0*np.pi**2/(128*n*n);rng=np.random.default_rng(741);N=80;univ=np.arange(M);reduced=np.unique(np.r_[np.arange(29),rng.choice(univ,250,False)]);rf=rng.choice(reduced,N,False);opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.tol_feas=1e-9;opt.tol_gap_abs=1e-9;skew=np.abs(p0).max();x0=p0[free];x=x0.copy();center=x.copy();cuts=[];rhs=[];score=0;t0=time.monotonic();normalize=np.sum(d,axis=1);assert np.max(abs(normalize-1))<1e-12

def frame(x,rows):
 vals=[];aa=[]
 for I in np.array_split(rows,1+len(rows)//24):
  z=labs[I]; rr=lookup[k-j,z[:,j],z[:,k]].astype(np.int32);slots=sl[rr];p=p0.copy();p[free]=x;h=p[rr];sq=1/np.sqrt(d[I]);H=np.zeros((len(I),n,n),complex);H[:,j,k]=.5j*h*sq[:,j]*sq[:,k];H+=H.conj().swapaxes(1,2);v,V=np.linalg.eigh(H);u=V[:,:,0]*sq; jac=(u[:,j].conj()*u[:,k]).imag;A=np.zeros((len(I),K+1));np.add.at(A,(np.arange(len(I))[:,None],slots),jac);vals.extend(-v[:,0]);aa.extend(A[:,:K]);
 return np.asarray(vals),np.asarray(aa)

pen=350.; norm0,xx=frame(x0,reduced);original=dict(zip(reduced,norm0));print('baseline norm sample',max(norm0),min(norm0), 'K',K,'area',base,flush=True)
for it in range(45):
 vals,A=frame(x,rf);N0=np.array([original[i] for i in rf]);rhs.extend(1-vals+A@x);cuts.extend(A);excess=vals>1;mix=min(1.,np.min((1-N0[excess])/(vals[excess]-N0[excess])) if excess.any() else 1.);mix=max(0,mix);xc=x0+mix*(x-x0);sc=op@(xc-x0)
 if sc>score or it==0:
  if it%5==0 and it:
   test,vv=frame(xc,reduced);bad=test>1;t2=min(1.,np.min((1-norm0[bad])/(test[bad]-norm0[bad])) if np.any(bad) else 1.);t2=max(0,t2);xc=x0+t2*(xc-x0);sc*=t2
  if sc>=score:
   score=sc; center=xc.copy();np.savez(wd/'band2-sampled.npz',x=xc,area=base+sc,sample=reduced)
 rs=sparse.csc_matrix(np.vstack(cuts));b=np.array(rhs);P=sparse.diags(np.full(K,pen),format='csc');sv=clarabel.DefaultSolver(P,-op-pen*center,rs,b,[clarabel.NonnegativeConeT(len(b))],opt);sol=sv.solve();u=np.array(sol.x);damp=.75 if it%4==0 else .45;x=center+damp*(u-center)
 if it%8==7:
  keep=(np.array(sol.z)>1e-8)|(b-rs@u<.00002);cuts=list(rs[keep].toarray());rhs=list(b[keep]);rf=np.unique(np.r_[rf[np.argsort(vals)[-25:]],rng.choice(reduced,65,False)])
 print(it,'sample-only',base+score,'pretest',base+op@(x-x0),'worst',vals.max(),'mix',mix,'sec',round(time.monotonic()-t0,1),flush=True)
