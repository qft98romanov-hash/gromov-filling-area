from pathlib import Path
from types import SimpleNamespace
import os,sys,time,json,bisect
import numpy as np
from scipy.sparse import csr_matrix,vstack,diags,eye
here=Path(__file__).resolve().parent;work=here.parent;wide=work/'wide';root=here.parents[1]/'opt26'/'fuse';sys.path.insert(0,str(root/'oriented'));from weights import key,geometric_weights
sys.path.insert(0,str(root.parent/'rank'/'deps'));import clarabel
start=time.monotonic();nl=356;nv=412;ds=[];old=[];seed=np.load(wide/'wideqp.npz');x0=np.r_[seed['x'],np.zeros(56)];trials=[];base=x0.copy()
for i in range(3):
 f=np.load(wide/'newsrc'/f'data{i}.npz');d=SimpleNamespace(**dict(f));d.level=i;d.n=int(d.n);d.m=len(d.rr);d.j,d.k=np.triu_indices(d.n,1);d.dg=np.arange(d.n);d.dn=seed[f'd{i}'].copy();d.dn/=d.dn.sum(1)[:,None];d.ids[d.ids<0]=nv;d.mult=np.where(d.den,1/np.maximum(1,d.den),0);d.cols=d.ids[d.rr];d.muls=d.mult[d.rr];ds.append(d);old.append(np.load(root/f'data{i}.npz'))
d=ds[-1];o=np.zeros(nv+1);np.add.at(o,d.ids,d.mult*d.weight);obj=o[:-1]*np.pi**2/(128*d.n**2);sig=np.ones(56);sig[0]=-1;obj[356:]=-sig*np.pi**2/112
sp=json.loads((root/'oriented'/'joint_fixed-L2.json').read_text());g=sp['grid'];lab=[bisect.bisect_right(g,4*56-abs(8*i-4))-1 for i in range(56)];keys={k:i for i,k in enumerate(sorted(geometric_weights(56,g)[0]))};ids=[];mul=[]
for i,j in zip(*np.triu_indices(57,1)):
 if j==56:ids.append(nl+i);mul.append(1.)
 else:
  a=keys[key(56,j-i,lab[i],lab[j],len(g)-1)];ids.append(d.ids[a]);mul.append(d.mult[a]);
q=SimpleNamespace(level=3,n=57,m=1);q.ids=np.asarray(ids);q.mult=np.asarray(mul);q.rr=np.arange(len(ids))[None,:];q.cols=q.ids[q.rr];q.muls=q.mult[q.rr];q.j,q.k=np.triu_indices(57,1);q.dg=np.arange(57);q.dn=np.full((1,57),1/57);ds.append(q)
def old_lift(v):
 y=np.zeros(nv)
 for d,f in zip(ds,old):
  q=d.den==1; p=np.r_[v[:312],0][np.where(f['ids']<0,312,f['ids'])]*np.where(f['den'],1/np.maximum(1,f['den']),0);y[d.ids[q]]=p[q]
 if len(v)>=368:y[nl:]=v[312:368]
 return y
for ff in ['primal2_candidate','primal3_candidate']:
 trials.append(old_lift(np.load(root/(ff+'.npz'))['x']))
for ff in ['snapshot_1','snapshot_2','snapshot_3','snapshot_4','qp','quick','mix','cap2','phase_newton','hybrid','disk']:
 try:trials.append(old_lift(np.load(here/(ff+'.npz'))['x']))
 except:pass
trials.append(old_lift(np.load(work/'upper'/'stationary_candidate.npy')))
trials.append(np.r_[np.load(wide/'allqp.npz')['x'],np.zeros(56)])
for ff in ['candidate-oracle','candidate-snap','candidate-w3','candidate-trust','candidate-freeze']:
 f=np.load(wide/(ff+'.npz'));v=np.zeros(nv);b=np.array(json.loads((root/'verified-primal-final'/'optimized-L0.json').read_text())['p'])/1e14
 for d,pp in zip(ds,[b,f['p1'],f['p2']]):
  ii=d.den==1;v[d.ids[ii]]=pp[ii]
 trials.append(v)
for ff in ['cert3','cert4']:
 v=x0.copy();z=json.loads((here/ff/'sectors.json').read_text());v[nl:]=-np.array(z['c'])/z['Q'];trials.append(v)
V=[];groups=[np.unique(d.ids[d.den==1]) for d in ds[:3]]+[np.arange(nl,nv)]
for y in trials:
 for gr in groups:
  v=np.zeros(nv);v[gr]=y[gr]-x0[gr];norm=np.linalg.norm(v)
  if norm>1e-8:V.append(v/norm)
V.append(x0/np.linalg.norm(x0));U,ss,_=np.linalg.svd(np.stack(V,axis=1),full_matrices=False);U=U[:,ss>2e-5];dim=U.shape[1];o=U.T@obj
if (here/'subspace_base.npz').exists() and os.getenv('REUSE'):
 seed=np.load(here/'subspace_base.npz');new=np.asarray(seed['x']);dx=new-x0;v=dx-U@(U.T@dx);u=np.linalg.norm(v)
 if u>1e-10:U=np.column_stack([U,v/u]);dim=U.shape[1];o=U.T@obj
 for i,d in enumerate(ds):d.dn=seed[f'd{i}'].copy()
 base=new
print('dimension',dim,'base',obj@base,flush=True)
# reuse logdet optimization for nontrivial constraints
exec((here/'cap2.py').read_text().split('def matrix(d,w):')[1].split('sys.path.insert(0,str(root.parent')[0].split('def fixednorm')[0].strip() if False else 'pass')
source=(here/'cap2.py').read_text();exec(source[source.index('def matrix(d,w):'):source.index('sys.path.insert(0,str(root.parent')]);
def convert(d,ix,db):
 a=np.zeros((len(ix),nv+1));np.add.at(a,(np.arange(len(ix))[:,None],d.cols[ix]),db*d.muls[ix]);return a[:,:-1]
x=base.copy();best=obj@base;bestx=base.copy();cuts=[];rhs=[];lx=[];lu=[];ld=[];lv=[]
settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1;settings.tol_feas=2e-9;settings.tol_gap_abs=2e-9;settings.tol_gap_rel=2e-9;pen=1.; rad=.0008
for it in range(int(os.getenv('NITER','130'))):
 mx=0;dz=[];sv=[]
 for d in ds:
  pp=np.r_[x,0][d.ids]*d.mult; w=pp[d.rr];H=matrix(d,w);sc=fixednorm(H,d.dg,d.dn);inds=np.flatnonzero(sc>(.9965 if it==0 else .99992)) if d.level<3 else np.array([0]);dd=d.dn.copy();sc0=sc.copy()
  for q in np.array_split(inds,max(1,(len(inds)+100)//101)):
   if not len(q):continue
   row,b=opt_block(d,H[q].copy(),d.dn[q]*sc[q,None]);ns=row.sum(1);sel=ns<sc[q];dd[q[sel]]=row[sel]/ns[sel,None];sc[q[sel]]=ns[sel];A=convert(d,q,b);av=A@x;ad=av>(.996 if it==0 else .99984)
   if ad.any():cuts.append(A[ad]@U);rhs.append(1-A[ad]@x0)
  mx=max(mx,sc.max());d.dn=dd;dz.append(dd*sc[:,None]);sv.append(sc)
 val=obj@x;upper=val/mx;lx.append(x.copy());lu.append(np.concatenate(sv));ld.append([z.astype(np.float32) for z in dz]);lv.append(val)
 wg=np.zeros(len(lx));wg[-1]=1/mx
 if len(lx)>1:
  from scipy.optimize import linprog
  ma=np.stack(lu);sel=ma.max(0)>.995;lp=linprog(-np.asarray(lv),A_ub=ma[:,sel].T,b_ub=np.ones(sum(sel)),bounds=(0,None),method='highs');wm=np.maximum(lp.x,0);wm/=np.max(wm@ma)
  if wm@lv>upper:upper=wm@lv;wg=wm
 if upper>best:
  best=upper;bestx=wg@np.stack(lx);out=dict(x=bestx,area=best)
  for i,d in enumerate(ds):
   r=sum(wg[j]*ld[j][i].astype(float) for j in np.flatnonzero(wg));out['d'+str(i)]=r/r.sum(1)[:,None]
  np.savez(here/'subspace_base.npz',**out)
 if len(lx)>38:
  keep=[j for j in range(len(lx)) if wg[j]>1e-9 or j>=len(lx)-15];lx=[lx[j] for j in keep];lu=[lu[j] for j in keep];lv=[lv[j] for j in keep];ld=[ld[j] for j in keep]
 cc=np.vstack(cuts);bb=np.concatenate(rhs);z=U.T@(bestx-x0);R=rad*(1+np.abs(z)*30);C=vstack([csr_matrix(cc),eye(dim),-eye(dim)],format='csc');bound=np.r_[bb,z+R,-z+R];P=diags(np.full(dim,pen),format='csc');solution=clarabel.DefaultSolver(P,-o-pen*z,C,bound,[clarabel.NonnegativeConeT(len(bound))],settings).solve();v=np.array(solution.x);cand=x0+U@v
 if it%8==7:
  idx=np.union1d(np.flatnonzero(np.asarray(solution.z)[:len(bb)]>1e-8),np.argsort(cc@z-bb)[-450:]);cuts=[cc[idx]];rhs=[bb[idx]]
 x=.84*cand+.16*bestx if it%4!=3 else .33*cand+.67*bestx
 print(it,'best',round(best,10),'curr',round(val/mx,10),'pred',round(obj@cand,10),'err',round(mx-1,7),'sec',round(time.monotonic()-start,1),flush=True)
