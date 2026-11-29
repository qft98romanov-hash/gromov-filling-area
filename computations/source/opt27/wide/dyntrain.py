"""Three-level optimization on Tang's full grids; cutting planes for disk SDP relaxation."""
from pathlib import Path
from types import SimpleNamespace
from scipy import sparse
import json,sys,time,os
import numpy as np
from scipy.optimize._highspy._core import _Highs
r=Path(__file__).resolve().parent; src=r.parent/'bulk'; orig=r.parents[1]/'opt26'; sys.path.insert(0,str(orig/'rank'/'deps')); import clarabel
start=time.monotonic();rng=np.random.default_rng(88)
D=[]
for l in range(3):
 f=np.load(src/f'real{l}.npz'); d=SimpleNamespace(n=int(f['n']),rr=f['rr'],grid=f['grid'],ids=f['ids'],den=f['den'],wg=f['weight'],seed=f['p'],d=f['d'],old=f['old_code']); d.m=len(d.rr); d.d/=d.d.sum(1)[:,None]; d.nw=d.ids.max()+1;d.j,d.k=np.triu_indices(d.n,1);d.active=np.arange(0,d.m,max(1,d.m//400));d.l=l;D.append(d)
nv=max(d.nw for d in D);x=np.zeros(nv)
for d in D:
 d.mult=np.where(d.den,1/np.maximum(d.den,1),0);d.ids[d.ids<0]=nv;x[d.ids[d.den==1]]=d.seed[d.den==1]
d=D[-1]; obj=np.bincount(d.ids,d.wg*d.mult,minlength=nv+1)[:-1]*np.pi**2/(128*d.n*d.n)
def loadseed():
 for f in ['qp','candidate']:
  p=r.parent/'joint'/(f+'.npz');
  if p.exists():
   s=np.load(p);print('seed',p,float(s['area']),flush=True)
   for d in D:
    old=np.load(orig/'fuse'/f'data{d.l}.npz');c=np.r_[s['x'],0][old['ids']];c=np.where(old['den']>0,c/np.maximum(1,old['den']),0);new=d.den==1;x[d.ids[new]]=c[d.old[new]]
   break
seed=np.load(sys.argv[1]);x=seed['x'].copy();
for d in D:d.d=seed[f'd{d.l}'];d.d/=d.d.sum(1)[:,None]
best=0;bestx=x.copy(); allcuts=[];ncut=0;best_score=0.;proposal=None;tag=sys.argv[2]
# Real Gram residuals require complex eigenvectors only for those tests that fail.
def matrices(d,xx,rows):
 H=np.zeros((len(rows),d.n,d.n),complex);H[:,d.j,d.k]=.5j*xx[d.rr[rows]];return H+H.conj().swapaxes(1,2)
def norm(d,xx,rows):
 H=matrices(d,xx,rows);iv=1/np.sqrt(d.d[rows]); return -np.linalg.eigvalsh(H*iv[:,None,:]*iv[:,:,None])[:,0]
def optimal(d,H,diag):
 batch=len(H);ind=np.arange(d.n);row=diag.copy();I=np.eye(d.n);eig=np.linalg.eigvalsh(H+I*row[:,:,None])[:,0];row+=np.maximum(0,-eig+0.00015)[:,None]+.00012
 for mu in [.00012,.000022,.0000035,.00000045]:
  for _ in range(10):
   H[:,ind,ind]=row;inv=np.linalg.inv(H);g=mu*inv[:,ind,ind].real-1
   step=np.linalg.solve(mu*abs(inv)**2,g[:,:,None])[:,:,0];sz=np.sqrt(np.maximum(0,np.sum(g*step,axis=1)/mu));row+=step*np.where(sz<.32,1,.98/(1+sz))[:,None];
   if max(sz)<.10:break
 H[:,ind,ind]=row;iv=np.linalg.inv(H);h=np.sqrt(np.maximum(iv[:,ind,ind].real,1e-13));a=-iv[:,d.j,d.k].imag/(h[:,d.j]*h[:,d.k]);return row,a

# Coupled geometry for both inherited levels.
def read_graph(n):
 q=np.load(r/f'graph{n}.npz');idx=q['indices'];K=len(idx);dat=np.memmap(r/f'graph{n}.bin','u1',mode='r',shape=(K,(K+7)//8));return idx,q['core'],dat
Gs=[read_graph(n) for n in (14,28)]
for d in D: d.cache=np.zeros(d.m);d.fwd={}

def neigh(x,rows,graph):
 idx,core,M=graph;ww=x[idx];K=len(idx);rem=(1<<K)-1;pn=np.full(K,-1,np.int32);nn=np.zeros(K)
 for ii in np.argsort(ww)[::-1]:
  test=int.from_bytes(M[ii],'little')&rem;rem^=test
  if test:
   aa=np.frombuffer(test.to_bytes((K+7)//8,'little'),np.uint8);js=np.flatnonzero(np.unpackbits(aa,bitorder='little')[:K]);nn[js]=ww[ii];pn[js]=idx[ii]
  if rem==0:break
 return idx,nn,pn

def aggregates(d):
 if d.l==2:return np.arange(d.m),np.full(d.m,-1,np.int32),d.cache
 ix,nn,pn=neigh(d.cache,None,Gs[d.l]);core=Gs[d.l][1] if d.l==1 else np.zeros(len(ix),bool);sing=core&(d.cache[ix]>=nn);xv=(d.cache[ix]+nn)*.5;xv[pn<0]=0;xv[sing]=d.cache[ix[sing]];pn[sing]=-1
 return ix,pn,xv

def coupled_assess(d,x,full,it):
 xx=np.r_[x,0][d.ids]*d.mult;rs=np.arange(d.m) if full else d.active;d.cache[rs]=np.concatenate([norm(d,xx,c) for c in np.array_split(rs,1+len(rs)//280)]);ii,jj,cost=aggregates(d);sort=np.argsort(cost);pick=sort[-90:];extra=sort[cost[sort]>.9973][:-90];
 if len(extra):pick=np.r_[pick,rng.choice(extra,min(60,len(extra)),replace=False)]
 other=jj[pick];rows=np.unique(np.r_[ii[pick],other[other>=0]]);new=[]
 for rs in np.array_split(rows,max(1,(len(rows)+63)//64)):
  H=matrices(d,xx,rs);dc,pr=optimal(d,H,d.d[rs]*d.cache[rs,None]);s=dc.sum(1);sel=s<d.cache[rs];d.d[rs[sel]]=dc[sel]/s[sel,None];d.cache[rs[sel]]=s[sel];ppt=d.rr[rs];a=np.zeros((len(rs),nv+1));np.add.at(a,(np.arange(len(rs))[:,None],d.ids[ppt]),pr*d.mult[ppt]);
  for row,grad in zip(rs,a[:,:-1]):d.fwd[int(row)]=grad.copy()
 for i,j in zip(ii[pick],jj[pick]):
  g=d.fwd[int(i)] if j<0 else .5*(d.fwd[int(i)]+d.fwd[int(j)]);
  if g@x>(.997 if it==0 else .99965):new.append(g)
 if full:
  ii,jj,cost=aggregates(d)
  sd=np.argsort(cost);sel=sd[cost[sd]>.9979];extra=sel[:-850];hs=sel[-850:];xxs=rng.choice(extra,min(560,len(extra)),replace=False) if len(extra) else [];q=np.unique(np.r_[hs,np.array(xxs,int)]);j=jj[q];d.active=np.unique(np.r_[ii[q],j[j>=0],rows]);
 else:
  orignew=cost.copy();orignew[pick]=.5*(d.cache[ii[pick]]+d.cache[np.maximum(0,jj[pick])]);sing=jj[pick]<0;orignew[pick[sing]]=d.cache[ii[pick[sing]]];cost=orignew
 return cost.max(),[np.asarray(new)] if new else []

pen=float(os.environ.get('PEN','30'));par=clarabel.DefaultSettings();par.verbose=False;par.max_threads=1;par.tol_feas=1e-8;par.tol_gap_abs=1e-8
for it in range(80):
 full=it%11==0
 if full and it and proposal is not None:x=proposal.copy()
 worst=0;new=[]
 for d in D:
  v,cc=coupled_assess(d,x,full,it);worst=max(worst,v);new+=cc
 if not full and obj@x/worst>best_score:
  best_score=obj@x/worst;proposal=x.copy()
 if full:
  value=obj@x/worst;best_score=0.;proposal=None
  if value>best:
   best=value;bestx=x/worst;np.savez(r/(tag+'-tmp.npz'),x=bestx,area=best,**{f'd{d.l}':d.d for d in D},**{f'cost{d.l}':d.cache/worst for d in D});(r/(tag+'-tmp.npz')).replace(r/(tag+'-best.npz'))
 if len(new):allcuts.append(sparse.csr_matrix(np.vstack(new)));ncut+=sum(len(t) for t in new)
 print(it,full,round(best,9),round(obj@x,8),round(worst,7),ncut,round(time.monotonic()-start,1),flush=True)
 if not allcuts:break
 A=sparse.vstack(allcuts,format='csc');P=sparse.diags(np.full(nv,pen),format='csc');q=-obj-pen*bestx
 radius=.00045 if it<15 else .0012
 AB=sparse.vstack([A,sparse.eye(nv),-sparse.eye(nv)],format='csc');bb=np.r_[np.ones(A.shape[0]),bestx+radius,radius-bestx]
 solver=clarabel.DefaultSolver(P,q,AB,bb,[clarabel.NonnegativeConeT(len(bb))],par);sol=solver.solve(); v=np.array(sol.x)
 if it%10==8:x=.30*v+.7*bestx
 else:x=.8*v+.2*bestx
 if it%28==25 and len(allcuts)>3:
  y=np.array(sol.z)[:A.shape[0]];slack=1-A@v;take=(y>5e-8)|(slack<.002);allcuts=[A[take].tocsr()];ncut=take.sum()
 if it in (24,60):pen*=.75
