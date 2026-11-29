"""Projected primal/dual SDP with a growing set of profiles on the 684-weight full grid."""
from pathlib import Path
from types import SimpleNamespace
import os,sys,time,numpy as np
from scipy.sparse import csr_matrix,vstack,eye,diags
here=Path(__file__).resolve().parents[1];wk=here.parent;real=wk/'real';bulk=wk/'bulk';old=wk.parent/'opt26';dns=here/'high';sys.path.insert(0,str(old/'rank'/'deps'));import clarabel
start=time.monotonic();nv=747;ds=[];rng=np.random.default_rng(774345);seed=np.load(sys.argv[1]);x0=seed['x'].copy();base=x0.copy();trials=[];adj=[];tag=sys.argv[2]
for lev in range(3):
 f=np.load(bulk/f'fine{lev}.npz');keys=f['keys'];d=SimpleNamespace(level=lev,n=int(f['n']),rr=f['rr'],ids=f['ids'],den=f['den'],weight=f['weight'],dn=seed[f'd{lev}'].copy(),keys=keys,grid=f['grid']);d.m=len(d.rr);d.rs=np.arange(d.m);d.dg=np.arange(d.n);d.j,d.k=np.triu_indices(d.n,1);d.mult=np.where(d.den>0,1/np.maximum(d.den,1),0);d.ids[d.ids<0]=nv;d.dn/=d.dn.sum(1)[:,None];d.act=d.rs;ds.append(d)
d=ds[-1];obj=np.bincount(d.ids,d.mult*d.weight,minlength=nv+1)[:-1]*np.pi**2/(128*56**2)
for ff in list(bulk.glob('*best.npz'))+list(bulk.glob('*trial.npz'))+list(bulk.glob('d[0-9]*.npz'))+list((here/'m4').glob('*.npz')):
 try:
  zz=np.load(ff);v=zz['x'];
  if len(v)==nv:trials.append(v.copy())
 except:pass
# Piecewise scaling of movement in overlapping groups of separations/positions, enlarged selectively.
for d in ds:
 idx=d.ids[d.den==1];lab=d.keys[d.den==1];k,u,v=lab.T;rad=np.maximum(abs(d.grid[u]+d.grid[u+1]),abs(d.grid[v]+d.grid[v+1]))/(8*d.n);dist=np.minimum(k,d.n-k)/d.n
 adj.append([idx,idx[dist<.26],idx[dist>=.26],idx[rad<.75],idx[rad>=.75],idx[(k%2)==0],idx[(k%2)==1]])
V=[]
for si,y in enumerate(trials):
 for gr in adj:
  for ks in gr:
   if not len(ks):continue
   v=np.zeros(nv);v[ks]=y[ks]-x0[ks];norm=np.linalg.norm(v)
   if norm>1e-8:V.append(v/norm)
for d in ds:
 ix=d.ids[d.den==1];v=np.zeros(nv);v[ix]=x0[ix];V.append(v/np.linalg.norm(v))
V.append(x0/np.linalg.norm(x0));U,ss,_=np.linalg.svd(np.stack(V,axis=1),full_matrices=False);U=U[:,ss>1e-4];dim=U.shape[1];o=U.T@obj
print('basis',dim,'x0',obj@x0,'source',sys.argv[1],flush=True)
source=(here/'faster.py').read_text();exec(source[source.index('def matrix(d,w):'):source.index('sys.path.insert(0,str(root.parent')])
settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1;settings.tol_gap_rel=1e-9;settings.tol_gap_abs=1e-9;settings.tol_feas=1e-9
k0=(11/15)**2;k1=(25/29)**2;weights=np.array([k0,k1-k0,1-k1]);labels=[]; bestm=np.ones(3);cuts=[];bs=[];bestx=x0.copy();best=float(obj@x0);x=x0.copy();linear=[];rad=float(os.getenv('RADIUS','.0014'));pen=float(os.getenv('PEN','3')); freq=int(os.getenv('FULL_FREQ','12'))
for it in range(int(os.getenv('NITER','120'))):
 full=it%freq==0;mx=0;diag_count=0;bounds=[]
 for d in ds:
  ids=d.rs if full else d.act;vals=np.zeros(len(ids));p=np.r_[x,0][d.ids]*d.mult
  for q in np.array_split(np.arange(len(ids)),max(1,1+len(ids)//350)):
   ii=ids[q];H=matrix(d,p[d.rr[ii]]);vals[q]=fixednorm(H,d.dg,d.dn[ii])
  ix=np.flatnonzero(vals>(bestm[d.level]-(.0022 if it==0 else .0002))); maxopt=500 if full else 130
  if len(ix)>maxopt:
   sel=ix[np.argsort(vals[ix])];ix=np.r_[sel[-maxopt*3//4:], rng.choice(sel[:-maxopt*3//4],maxopt-maxopt*3//4,replace=False)]
  for q in np.array_split(ix,max(1,1+len(ix)//85)):
   if not len(q):continue
   ii=ids[q];H=matrix(d,p[d.rr[ii]]);dd,b=opt_block(d,H,d.dn[ii]*vals[q,None]);budget=dd.sum(1);good=budget<vals[q];d.dn[ii[good]]=dd[good]/budget[good,None];vals[q[good]]=budget[good];tab=d.rr[ii];A=np.zeros((len(q),nv+1));np.add.at(A,(np.arange(len(q))[:,None],d.ids[tab]),b*d.mult[tab]);A=A[:,:-1];sel=A@x>(bestm[d.level]-(.004 if it==0 else .00025))
   if sel.any():cuts.append(A[sel]@U);bs.append(1-A[sel]@x0);labels.extend([d.level]*sum(sel))
   diag_count+=len(q)
  mx=max(mx,vals.max());bounds.append(vals.max())
  if full:
   ids2=np.flatnonzero(vals>bestm[d.level]-.004);q=ids2[np.argsort(vals[ids2])];d.act=np.unique(np.r_[q[-450:],rng.choice(q[:-450],min(max(0,len(q)-450),220),replace=False),ids[ix]])
 envelopes=np.maximum.accumulate(bounds);mx=envelopes@weights;val=obj@x/mx
 if full and val>best:
  best=val;bestx=x/mx;bestm=envelopes/mx;np.savez(here/'m4'/(tag+'-best.npz'),x=bestx,area=best,budget=bestm,**{f'd{d.level}':d.dn for d in ds})
 core=np.vstack(cuts);bb=np.concatenate(bs);label=np.array(labels);cc=np.column_stack([core,-np.eye(3)[label]]);z=np.r_[U.T@(bestx-x0),bestm-1];dz=np.r_[rad*(1+20*abs(z[:-3])),np.full(3,.007)];T=np.zeros((3,len(z)));T[0,-3:]=weights;T[1,-3:-1]=[1,-1];T[2,-2:]=[1,-1];C=vstack([csr_matrix(cc),eye(dim+3),-eye(dim+3),csr_matrix(T)],format='csc');r=np.r_[bb,z+dz,-z+dz,0.,0.,0.];sol=clarabel.DefaultSolver(diags(np.full(dim+3,pen),format='csc'),-np.r_[o,0,0,0]-pen*z,C,r,[clarabel.NonnegativeConeT(len(r))],settings).solve();a=np.array(sol.x);cand=x0+U@a[:-3]
 # Every expensive full evaluation checks a deliberately damped proposal.
 x=(.25 if (it+1)%freq==0 else .7)*cand+(.75 if (it+1)%freq==0 else .3)*bestx
 if it%5==4:
  slack=bb-cc@a;idx=np.union1d(np.flatnonzero(np.asarray(sol.z)[:len(bb)]>5e-8),np.argsort(slack)[:500]);cuts=[core[idx]];bs=[bb[idx]];labels=label[idx].tolist()
 print(it,full,'best',round(best,9),'value',round(val,9),'pred',round(obj@cand,9),'err',round(mx-1,7),'budget',bestm.round(5),'sec',round(time.monotonic()-start,1),flush=True)
