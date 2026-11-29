import sys,json,bisect,time,numpy as np
from pathlib import Path
BASE=Path('../../opt26/fuse').resolve();sys.path.insert(0,str(BASE/'oriented'))
from weights import geometric_weights,key
from geom import levels,profiles
l,b=map(int,sys.argv[1:]);S=BASE/'verified-primal-final';par=json.loads((S/f'optimized-L{l-1}.json').read_text());old=json.loads((S/f'optimized-L{l}.json').read_text());n=old['n'];pn=par['n'];g=old['grid'];pg=par['grid'];src=np.load(f'patterns{n}-{b}.npz');pats=src['rr'];op=np.load(BASE/f'data{l}.npz')['rr'];pa=np.load(BASE/f'data{l-1}.npz')['rr'];D0=np.array(old['d'])/old['T'];Dp=np.array(par['d'])/par['T'];ko=sorted(geometric_weights(n,g)[0]);kp={k:i for i,k in enumerate(sorted(geometric_weights(pn,pg)[0]))};mid=[bisect.bisect_right([4*x for x in pg],a+c)-1 for a,c in zip(g,g[1:])];ix=np.array([kp[key(pn,k//2,mid[u],mid[v],len(pg)-1)] if k%2==0 else -1 for k,u,v in ko]);ii,jj=np.triu_indices(n,1);i,j=np.triu_indices(pn,1);oh={v.tobytes():t for t,v in enumerate(op)};ph={v.tobytes():t for t,v in enumerate(pa)};cache={};perm=[(sg*np.arange(pn)+t)%pn for sg in (1,-1) for t in range(pn)]
def lookup(mat):
 a=mat[i,j].tobytes()
 if a in cache:return cache[a]
 for s in perm:
  obj=ph.get(mat[s[i],s[j]].tobytes());
  if obj is not None:
   d=np.empty(pn);d[s]=Dp[obj];cache[a]=d;return d
 raise ValueError('missing case')
dia=np.empty((len(pats),n));cnt=0
for v,r in enumerate(pats):
 o=oh.get(r.tobytes());
 if o is not None:dia[v]=D0[o];cnt+=1;continue
 mat=np.zeros((n,n),dtype='int16');mat[ii,jj]=ix[r];mat+=mat.T.copy()
 for u in (0,1):dia[v,u::2]=lookup(mat[u::2,u::2])*.5
print('old',cnt,'parent patterns',len(cache),'new',pats.shape,flush=True)
np.savez(f'diag{n}-{b}.npz',d=dia)
