from pathlib import Path
import numpy as np,sys,json,time
from itertools import combinations
from bisect import bisect_right
sys.path.insert(0,'../../opt26/fuse/oriented');from weights import geometric_weights,key
R=Path('../../opt26/report'); typ=sys.argv[1]; off=0;start=time.monotonic()
for l in range(3):
 o=json.loads((R/f'optimized-L{l}.json').read_text()); g=json.loads(Path(f'{typ}{l}.grid').read_text());n=o['n'];og=o['grid'];labels=np.fromfile(f'{typ}{l}.bin','u1').reshape(-1,n);keys=sorted(geometric_weights(n,g)[0]);oks=sorted(geometric_weights(n,og)[0]);M=len(labels);m=len(g)-1;ol=len(og)-1;code={k:i for i,k in enumerate(keys)};oc={k:i for i,k in enumerate(oks)}; old_sub=np.searchsorted(og, (np.array(g[1:])+g[:-1])*.5)-1;old_code=np.array([oc[key(n,k,old_sub[a],old_sub[b],ol)] for k,a,b in keys]);p=np.array(o['p'])/o['T'];p=p[old_code];w=np.array([geometric_weights(n,g)[0].get(k,0) for k in []]);ws=geometric_weights(n,g)[0];w=np.array([ws[k] for k in keys]);jj,kk=np.triu_indices(n,1)
 def mat(labels,code,m):
  look=np.array([[[code.get(key(n,k,a,b,m),0) for b in range(m)] for a in range(m)] for k in range(n)],'uint16');return look[kk-jj,labels[:,jj],labels[:,kk]]
 patt=mat(labels,code,m);olds=mat(np.fromfile(f'old{l}.bin','u1').reshape(-1,n),oc,ol);roworder=np.lexsort(olds.T[::-1]);oby={r.tobytes():i for i,r in enumerate(olds[roworder])};dig=np.array(o['d'])/o['T'];d=np.empty((M,n));olabs=old_sub[labels]; perms=[];lookup={};
 for r in range(2*n):
  for s in (1,-1):
   ix=(r+s*np.arange(n))%(2*n);perms.append((ix%n,ix>=n))
 for j in range(0,M,1000):
  labs=olabs[j:j+1000]; lex=np.empty(labs.shape,int);lex[:]=ol; perm=np.ones(labs.shape,int);ixr=np.arange(len(labs))
  for ix,flip in perms:
   opts=np.where(flip, ol-1-labs[:,ix],labs[:,ix]);neq=lex!=opts;i=np.argmax(neq,axis=1);sel=lex[ixr,i]>opts[ixr,i];lex[sel]=opts[sel];perm[sel]=ix
  olds=mat(lex,oc,ol);inds=[oby[r.tobytes()] for r in olds];di=dig[inds];d[j+ixr[:,None],perm]=di
 if l:
  ids=np.full(len(keys),-1);den=np.zeros(len(keys),dtype=int);new=[]
  for kx,(k,u,v) in enumerate(keys):
   if min(g[u],g[v])< -4*n+16 or max(g[u+1],g[v+1])>4*n-16:new.append(kx);continue
   if k%2:continue
   a=bisect_right([4*x for x in pg],g[u]+g[u+1])-1;b=bisect_right([4*x for x in pg],g[v]+g[v+1])-1;pk=pc[key(n//2,k//2,a,b,len(pg)-1)];ids[kx]=prev[pk];den[kx]=dt[pk]*2
 else:
  cg=json.loads(Path('real0.grid').read_text());sub=np.searchsorted(cg,(np.array(g[1:])+g[:-1])*.5)-1;groups=[]
  for k,u,v in keys:
   ext=min(g[u],g[v]) < -4*n+16 or max(g[u+1],g[v+1]) > 4*n-16
   groups.append((1,k,u,v) if ext else (0,*key(n,k,sub[u],sub[v],len(cg)-1)))
  distinct=sorted(set(groups));lookupids={v:i for i,v in enumerate(distinct)};ids=np.array([lookupids[v] for v in groups]);den=np.ones(len(ids),dtype=int);new=[];off=len(distinct)

 ids[new]=np.arange(off,off+len(new));den[new]=1;off+=len(new);pg,pc,prev,dt=g,code,ids,den
 out=np.savez(f'{typ}{l}.npz',n=n,grid=g,rr=patt,weight=w,ids=ids,den=den,p=p,d=d,old_code=old_code,keys=keys);print(l,off,len(new),len(keys),M,round(time.monotonic()-start,1),flush=True)
