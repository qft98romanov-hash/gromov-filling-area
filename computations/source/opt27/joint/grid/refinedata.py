"""Refine the entire 14-grid at ±20; transport the old parent certificates."""
from pathlib import Path
from itertools import combinations
from bisect import bisect_right
import numpy as np,sys,json,time
work=Path(__file__).resolve().parent;root=work.parents[2];src=root/'opt27/bulk';sys.path.insert(0,str(root/'opt26/fuse/oriented'));from weights import geometric_weights,key
prop=np.load(sys.argv[1]);off=0;oldxs=[];dgs={};par=None
for lev in range(3):
 a=np.load(src/f'real{lev}.npz');og=a['grid'];n=int(a['n']);g=np.array(sorted(set(og)|{-20,20})) if lev==0 else og; m=len(g)-1;cg=len(og)-1;keys=sorted(geometric_weights(n,g)[0]);kwd=geometric_weights(n,g)[0];wt=np.array([kwd[k] for k in keys]);code={k:i for i,k in enumerate(keys)};oc={tuple(k):i for i,k in enumerate(a['keys'])};maps=np.searchsorted(og,(g[1:]+g[:-1])/2)-1;opos=np.array([oc[key(n,k,maps[u],maps[v],cg)] for k,u,v in keys]);
 if not lev:
  ids=np.arange(len(keys));den=np.ones(len(keys),int);off=len(keys);new=np.arange(len(keys));labs=np.fromfile(src/'half20.bin',dtype=np.uint8).reshape(-1,n);olabs=np.fromfile(src/'real0.bin',dtype=np.uint8).reshape(-1,n);jj,kk=np.triu_indices(n,1);lookup={r.tobytes():i for i,r in enumerate(olabs)};kk2=np.array([[[code.get(key(n,k,u,v,m),0) for v in range(m)] for u in range(m)] for k in range(n)],dtype=np.uint16);M=len(labs);rr=np.empty((M,len(jj)),np.uint16);dg=np.empty((M,n));oldidx=np.empty(M,np.int32);anc=prop['d0'];pidx=np.arange(n);perms=[((i+s*pidx)%(2*n)) for i in range(2*n) for s in (-1,1)]
  for lo in range(0,M,2500):
   sl=labs[lo:lo+2500];rs=np.arange(lo,lo+len(sl));rr[rs]=kk2[kk-jj,sl[:,jj],sl[:,kk]];lab=maps[sl];lex=np.full_like(lab,cg);pn=np.empty_like(lab);inds=np.arange(len(lab));
   for i in perms:
    ix=i%n;vv=np.where(i>=n,cg-1-lab[:,ix],lab[:,ix]);first=np.argmax(vv!=lex,axis=1);good=vv[inds,first]<lex[inds,first];lex[good]=vv[good];pn[good]=ix
   pi=np.fromiter((lookup[r.tobytes()] for r in lex.astype('uint8')),np.int32);oldidx[rs]=pi;dg[rs[:,None],pn]=anc[pi]
  np.save(work/'coarse_parents.npy',oldidx)
 else:
  ids=np.full(len(keys),-1);den=np.zeros(len(keys),dtype=int);new=[];pg,pc,pi,pd=par
  for j,(k,u,v) in enumerate(keys):
   if min(g[u],g[v])< -4*n+16 or max(g[u+1],g[v+1])>4*n-16:new.append(j);continue
   if k%2:continue
   u0=bisect_right(4*pg,g[u]+g[u+1])-1;v0=bisect_right(4*pg,g[v]+g[v+1])-1;i0=pc[key(n//2,k//2,u0,v0,len(pg)-1)];ids[j]=pi[i0];den[j]=2*pd[i0]
  ids[new]=np.arange(off,off+len(new));den[new]=1;off+=len(new);rr=a['rr'];dg=prop[f'd{lev}']
 oldxs.extend(a['ids'][opos][new].tolist());dgs[f'd{lev}']=dg;np.savez(work/f'twenty{lev}.npz',ids=ids,den=den,n=n,rr=rr,grid=g,keys=keys,weight=wt);par=(g,code,ids,den);print(lev,n,len(rr),off,flush=True)
omap=np.array(oldxs);np.save(work/'source_indices.npy',omap);np.savez(work/'twenty-seed.npz',x=prop['x'][omap],area=prop['area'],**dgs)
