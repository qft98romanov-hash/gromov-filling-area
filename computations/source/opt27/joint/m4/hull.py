"""Optimize joint coefficients in a convex cone spanned by recent full 747-parameter trials."""
from pathlib import Path
from scipy.optimize import linprog
from types import SimpleNamespace
import numpy as np,sys,time
here=Path(__file__).resolve().parent;b=here.parents[1]/'bulk';parent=here.parent;ds=[];base=np.load(b/'d40.npz');nv=747;args=[Path(p) for p in sys.argv[1:]];start=time.monotonic()
for l in range(3):
 f=np.load(b/f'fine{l}.npz');d=SimpleNamespace(n=int(f['n']),rr=f['rr'],ids=f['ids'],den=f['den'],wg=f['weight'],level=l);d.rs=np.arange(len(d.rr));d.dg=np.arange(d.n);d.j,d.k=np.triu_indices(d.n,1);d.ids[d.ids<0]=nv;d.mul=np.where(d.den>0,1/np.maximum(d.den,1),0);ds.append(d)
d=ds[-1];obj=np.bincount(d.ids,d.wg*d.mul,minlength=nv+1)[:-1]*np.pi**2/(128*d.n**2);s=(parent/'faster.py').read_text();exec(s[s.index('def matrix(d,w):'):s.index('sys.path.insert(0,str(root.parent')]);x0=base['x'];xarr=[];ar=[];vects=[];diags=[];best=0;bd=[base[f'd{d.level}'].copy() for d in ds];bx=x0.copy();td=bd
for it in range(22):
 src=base if it==0 else (np.load(args[it-1]) if it-1<len(args) else np.load(b/'dual-trial.npz'));xt=src['x'];f=[1,.75,.45,.80,.40,.7,.35,.9][it%8];x=bx+(xt-bx)*f if it else x0.copy();print('trial',it,'raw',obj@x,'alpha',f,flush=True);qall=[];dll=[]
 for d in ds:
  l=d.level;dn=(1-f)*bd[l]+f*src[f'd{l}'] if it else bd[l].copy();dn/=dn.sum(1)[:,None];p=np.r_[x,0][d.ids]*d.mul;y=np.empty(len(d.rs));
  for ix in np.array_split(d.rs,1+len(d.rs)//370):y[ix]=fixednorm(matrix(d,p[d.rr[ix]]),d.dg,dn[ix])
  ii=np.flatnonzero(y>(.99895 if it else .99935));rank=ii[np.argsort(y[ii])[::-1]]
  if it>0 and len(rank)>2600:rank=rank[:2600]
  for iset in np.array_split(rank,max(1,1+len(rank)//95)):
   if not len(iset):continue
   dd,_=opt_block(d,matrix(d,p[d.rr[iset]]),dn[iset]*y[iset,None]);ns=dd.sum(1);good=ns<y[iset];y[iset[good]]=ns[good];dn[iset[good]]=dd[good]/ns[good,None]
  qall.append(y);dll.append(dn.astype('float32'));print('level',l,'cost',y.max(),'active',len(ii),'sec',round(time.monotonic()-start,1),flush=True)
 U=np.concatenate(qall);vects.append(U);diags.append(dll);xarr.append(x);ar.append(obj@x);full=np.stack(vects,axis=1);relevant=np.max(full,axis=1)>.990;sol=linprog(-np.array(ar),A_ub=full[relevant],b_ub=np.ones(relevant.sum()),bounds=(0,None),method='highs');assert sol.success;weights=sol.x;area=-sol.fun
 if area>best:
  best=area;bx=weights@np.array(xarr);off=0;bd=[]
  for l,d in enumerate(ds):
   q=sum((weights[j]*full[off:off+len(d.rs),j])[:,None]*diags[j][l] for j in range(len(xarr)) if weights[j]>0);q/=q.sum(1)[:,None];bd.append(q);off+=len(d.rs)
  out=dict(x=bx,area=best,**{f'd{l}':q for l,q in enumerate(bd)});np.savez(here/'hull-best.npz',**out)
 print('certifiable mixture',it,area,'normalized',ar[-1]/U.max(),'weights',np.round(weights,4),flush=True)
