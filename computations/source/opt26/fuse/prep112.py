import json,sys,bisect
from pathlib import Path
import numpy as np
sys.path.insert(0,'oriented')
from weights import geometric_weights,key
parent=json.loads(Path('verified-primal-final/optimized-L2.json').read_text());b=int(sys.argv[1]);src=np.load('data112.npz' if b==1 else f'data112-band{b}.npz');grid=src['grid'].tolist();pg=parent['grid'];pn=56;n=112;nvar=len(src['free']);pat=src['rr']
pkeys={k:i for i,k in enumerate(sorted(geometric_weights(pn,pg)[0]))}
keys=sorted(geometric_weights(n,grid)[0]);midmap=[bisect.bisect_right([4*x for x in pg],a+c)-1 for a,c in zip(grid,grid[1:])]
ix=np.array([pkeys[key(pn,k//2,midmap[u],midmap[v],len(pg)-1)] if k%2==0 else -1 for k,u,v in keys])
p0=np.r_[np.array(parent['p'])/(2*parent['T']),0][ix]
pr=np.load('data2.npz')['rr'];dparent=np.array(parent['d'])/parent['T'];dparent/=dparent.sum(1)[:,None]
hashes={np.ascontiguousarray(k,dtype='int16').tobytes():i for i,k in enumerate(pr)}
lookup={}
ij=np.triu_indices(pn,1);jn,kn=np.triu_indices(n,1)
def get(block):
 key0=block[ij].tobytes()
 if key0 in lookup:return lookup[key0]
 for flip in (1,-1):
  for shift in range(pn):
   perm=(flip*np.arange(pn)+shift)%pn
   ky=block[perm[ij[0]],perm[ij[1]]].tobytes()
   if ky in hashes:
    idx=hashes[ky];DD=np.zeros(pn);DD[perm]=dparent[idx]
    lookup[key0]=DD
    return DD
 raise ValueError('did not find parent pattern')
diag=np.empty((len(pat),n))
for row,q in enumerate(pat):
 mat=np.zeros((n,n),dtype='int16');mat[jn,kn]=ix[q];mat+=mat.T.copy()
 for a in (0,1):diag[row,a::2]=get(mat[a::2,a::2])*.5
print('rows',len(pat),'unique subpatterns',len(lookup),'base area',src['w']@p0*np.pi**2/(128*n**2),flush=True)
np.savez(f'prepared112-{b}',p=p0,diag=diag)
