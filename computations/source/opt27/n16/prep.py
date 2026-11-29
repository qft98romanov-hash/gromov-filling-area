from pathlib import Path
from types import SimpleNamespace
import json,sys,numpy as np,math,bisect
from itertools import combinations
here=Path(__file__).resolve().parent; R=here.parents[1]/'opt26'/'report'/'oriented';sys.path.insert(0,str(R));from weights import key,geometric_weights
src=here.parent/'real'/'certC';off=0;typ=sys.argv[1]
for l in range(3):
 n=16*2**l;g=json.loads((here/f'{typ}{l}.grid').read_text());coarse=json.loads((src/f'bulk-L{l}.json').read_text());ng=coarse['n'];og=coarse['grid'];old={k:t/coarse['T'] for k,t in zip(sorted(geometric_weights(ng,og)[0]),coarse['p'])};geo=geometric_weights(n,g)[0];keys=sorted(geo);weight=np.array([geo[k] for k in keys]);m=len(g)-1;lookup={k:i for i,k in enumerate(keys)}
 ix=np.array([[[lookup.get(key(n,k,a,b,m),-1) for b in range(m)] for a in range(m)] for k in range(n)],np.int16);labs=np.fromfile(here/f'{typ}{l}.bin','u1').reshape(-1,n);j,k=np.triu_indices(n,1);rr=ix[k-j,labs[:,j],labs[:,k]]; assert rr.min()>=0
 ids=np.full(len(keys),-1);den=np.zeros(len(keys),int);p=np.zeros(len(keys));new=[]
 for vi,(k,a,b) in enumerate(keys):
  if l==0 or min(g[a],g[b])< -4*n+16 or max(g[a+1],g[b+1])>4*n-16:
   ids[vi]=off;den[vi]=1;off+=1;new.append(vi)
   # Pick nearby cells represented at the old angular spacing.
   vals=[]; u=(g[a]+g[a+1])*.5*ng/n;v=(g[b]+g[b+1])*.5*ng/n;uo=bisect.bisect_right(og,u)-1;vo=bisect.bisect_right(og,v)-1
   for h in range(1,ng):
    if l and h%2!=k%2:continue
    for a1 in range(max(0,uo-1),min(uo+2,len(og)-1)):
     for b1 in range(max(0,vo-1),min(vo+2,len(og)-1)):
      oq=key(ng,h,a1,b1,len(og)-1)
      if oq not in old:continue
      dist=((h-k*ng/n)*8)**2+max(og[a1]-u,0,u-og[a1+1])**2+max(og[b1]-v,0,v-og[b1+1])**2;vals.append((dist,old[oq]))
   vals.sort();vmin=vals[0][0];p[vi]=sum(t for dt,t in vals if dt<=vmin+1e-7)/sum(dt<=vmin+1e-7 for dt,t in vals)*(ng/n)**2
  elif k%2==0:
   a1=bisect.bisect_right([4*i for i in pg],g[a]+g[a+1])-1;b1=bisect.bisect_right([4*i for i in pg],g[b]+g[b+1])-1;pk=pc[key(n//2,k//2,a1,b1,len(pg)-1)];ids[vi]=pi[pk];den[vi]=pd[pk]*2;p[vi]=pp[pk]*.5
 d=np.ones((len(rr),n))/n
 np.savez(here/f'{typ}{l}.npz',n=n,grid=g,rr=rr,weight=weight,ids=ids,den=den,p=p,d=d,old_code=np.zeros(len(p),int),keys=keys);print(n,len(rr),off,weight@p*np.pi**2/(128*n*n),flush=True);pg,pc,pi,pd,pp=g,lookup,ids,den,p
