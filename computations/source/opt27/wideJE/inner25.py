from pathlib import Path
import sys,time,numpy as np
from scipy.sparse import csr_matrix,csc_matrix,vstack,hstack,eye
BASE=Path('../../opt26');sys.path.insert(0,str(BASE/'rank/deps'));import clarabel
P=Path('../bulk');seed=np.load('extend25-seed.npz');info=np.load('extend25.npz');born=info['born'];nv=len(born);orig=float(seed['area']);obj=info['objective'];xx=seed['x'];t=time.monotonic();states=[];from types import SimpleNamespace
for l in (1,2):
 f=np.load(P/f'fine{l}.npz');n=int(f['n']);p=np.r_[xx,0.][f['ids']]/np.maximum(f['den'],1);p[f['den']==0]=0
 if l==1:rr=np.load('rr25.npy',mmap_mode='r'); dg=np.load('d25.npy');km=np.full(len(p),nv);km[born]=np.arange(nv);mult=1;bas=np.copy(info['cos']);
 else:rr=f['rr'];dg=seed['d2'].copy();km=info['fmap'];mult=.5;bas=np.zeros(len(rr));
 j,k=np.triu_indices(n,1);co=np.zeros((len(rr),nv),np.uint8)
 for s in range(0,len(rr),740):
  r=rr[s:s+740];a=km[r];cn=np.zeros((len(r),nv+1),np.uint8);np.add.at(cn,(np.arange(len(r))[:,None],a),1);co[s:s+len(r)]=cn[:,:-1]
  if l==2:
   z=1/np.sqrt(dg[s:s+len(r)]);H=np.zeros((len(r),n,n),complex);H[:,j,k]=.5j*z[:,j]*z[:,k]*p[r];H+=H.conj().swapaxes(1,2);bas[s:s+len(r)]=-np.linalg.eigvalsh(H)[:,0]
 states.append(SimpleNamespace(n=n,p=p,rr=rr,d=dg,base=bas,km=km,j=j,k=k,co=co,mult=mult,ids=np.arange(len(rr)),act=np.arange(0,len(rr),max(1,len(rr)//1000)),di=np.arange(n)))
 print('prepare',n,len(rr),round(time.monotonic()-t,1),flush=True)

def mat(s,w,r):
 H=np.zeros((len(r),s.n,s.n),complex);H[:,s.j,s.k]=.5j*w[s.rr[r]];return H+H.conj().swapaxes(1,2)
def upper(s,w,r):
 H=mat(s,w,r);dg=1/np.sqrt(s.d[r]);return -np.linalg.eigvalsh(H*dg[:,:,None]*dg[:,None,:])[:,0]

def opt(s,w,r):
 H=mat(s,w,r);d=s.d[r].copy();e=np.linalg.eigvalsh(H+np.eye(s.n)*d[:,None,:])[:,0];d+=np.maximum(0,0.00009-e)[:,None]+.00008
 for mu in (.00008,.000011,1.4e-6,1.8e-7):
  for it in range(11):
   H[:,s.di,s.di]=d;iv=np.linalg.inv(H);grad=mu*iv[:,s.di,s.di].real-1.;step=np.linalg.solve(mu*abs(iv)**2,grad[:,:,None])[:,:,0];sz=np.sqrt(np.maximum(0,np.sum(grad*step,axis=1)/mu));d+=step*np.where(sz<.35,1.,.97/(1+sz))[:,None]
   if sz.max()<.1:break
 H[:,s.di,s.di]=d;iv=np.linalg.inv(H);ir=1/np.sqrt(iv[:,s.di,s.di].real);bt=-iv[:,s.j,s.k].imag*ir[:,s.j]*ir[:,s.k];a=np.zeros((len(r),nv+1));np.add.at(a,(np.arange(len(r))[:,None],s.km[s.rr[r]]),bt*s.mult);lb=(bt*w[s.rr[r]]).sum(1);return d,lb,a[:,:-1]

cuts=[];rhs=[];bscore=0.;c=np.zeros(nv);frozen=np.load('frozen-pure.npz'); unused=frozen['used'];y=frozen['inc'].copy();prev_delta=np.load('../widefine/b25best.npz')['inc'];prev_delta[unused]=0;oldcost=[];olddi=[];lasty=y.copy();qgrad=0
for it in range(110):
 if it==1:y=.65*prev_delta+.35*y
 full=it%9==0;cur=orig+obj@y;mx=1;dsave=[];cp=[];RS=[]
 for s in states:
  w=s.p+s.mult*np.r_[y,0][s.km];
  if full:
   cheap=s.base+s.mult*(s.co@np.abs(y));mask=cheap>.9988;ids=s.ids[mask];vals0=cheap.copy()
  else:ids=s.act;vals0=np.zeros(len(s.rr))+.97
  if len(ids):vals0[ids]=np.concatenate([upper(s,w,a) for a in np.array_split(ids,max(1,(len(ids)+499)//500))]);
  order=ids[np.argsort(vals0[ids])];ind=order[-70:];half=order[-240:-70:9];ind=np.unique(np.r_[ind,half]);
  if not len(ind):continue
  for rs in np.array_split(ind,max(1,len(ind)//52)):
   d,lb,g=opt(s,w,rs);u=d.sum(1);sel=u<vals0[rs];vals0[rs[sel]]=u[sel];s.d[rs[sel]]=d[sel]/u[sel,None];sel=lb>(.995 if it==0 else .9984);cuts.extend(g[sel]);rhs.extend((1-lb+g@y)[sel]);
  if full:
   sort=np.argsort(vals0);crit=sort[vals0[sort]>.9965];s.act=np.unique(np.r_[crit[-650:],crit[:-650: max(1,len(crit)//1100)],ind]);
  mx=max(mx,vals0.max());cp.append(vals0)
 if full:
  # A sparse formula also gives a diagonal witness for the cheap tests not enumerated at full evaluation.
  score=cur/mx
  if score>bscore:
   bscore=score;c=y.copy();tmp=Path('b25best-temp.npz');np.savez(tmp,area=score,norm=mx,inc=y,**{f'd{idx+1}':s.d for idx,s in enumerate(states)});tmp.replace('b25best.npz');
 print(it,full,'base',round(cur,7),'norm',round(mx,7),'score',round(cur/mx,7),'best',round(bscore,7),'cuts',len(cuts),'time',round(time.monotonic()-t,1),flush=True)
 if it%9==0:qgrad=0.;bestprop=None
 elif cur/mx>qgrad:qgrad=cur/mx;bestprop=y.copy()
 if it%9==8 and bestprop is not None:y=bestprop.copy();continue
 if len(cuts)>1800:
  aa=np.array(cuts);rrhs=np.array(rhs);sl=np.minimum(rrhs-aa@c,rrhs-aa@y);ii=np.argsort(sl)[:1050];cuts=[cuts[j] for j in ii];rhs=[rhs[j] for j in ii]
 unit=.001;rad=.001 if it<15 else .003;sc=200 if it<10 else 62;N=nv+1;AA=csr_matrix(np.array(cuts));a=vstack([hstack([AA,-np.ones((len(cuts),1))]),eye(N),-eye(N)],format='csc');bb=np.r_[np.array(rhs)/unit,np.where(np.isin(np.arange(nv),unused),0,c+rad)/unit,8.,np.where(np.isin(np.arange(nv),unused),0,-c+rad)/unit,0.];q=np.r_[-obj,orig]-sc*np.r_[c,0]/unit
 # Penalize change of a single weight moderately, allowing redistribution on 79 free pair classes.
 reg=.06 if it<18 else .018;q=np.r_[-obj,orig]-reg*np.r_[c,0]/unit;sett=clarabel.DefaultSettings();sett.verbose=False;sett.max_threads=1;st=clarabel.DefaultSolver(eye(N,format='csc')*reg,q,a,bb,[clarabel.NonnegativeConeT(len(bb))],sett);y2=np.array(st.solve().x)[:-1]*unit;y=c+[.3,.7,1.,.12][it%4]*(y2-c);y[unused]=0
