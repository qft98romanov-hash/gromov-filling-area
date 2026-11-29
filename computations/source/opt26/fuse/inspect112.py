import sys,json,time
from pathlib import Path
import numpy as np
sys.path.insert(0,'oriented')
from geom import profiles, levels
from weights import geometric_weights,key
root=Path('.')
p=json.loads((root/'verified-primal-final/optimized-L2.json').read_text())
grid=sorted({2*v for v in p['grid']}|{-440,440});n=112;b=1
start=time.monotonic()
print('start',len(grid),grid,flush=True)
w,P,I,N=levels(p,n,grid,b);print('levels',len(w),len(P),len(I),len(N),time.monotonic()-start,flush=True)
P=np.array(P,dtype='int16');ix,iy=np.triu_indices(n,1);parent=np.load('data2.npz');ids=np.full(len(w),-1);base=np.zeros(len(w))
for k,j in I:
 if j is not None:base[k]=p['p'][j]/(p['T']*2);ids[k]=j
for i,j in enumerate(N):ids[j]=-(i+2)
path=Path('data112.npz')
np.savez(path,w=w,rr=P,grid=grid,base=base,ids=ids,free=N)
print('saved',path.stat().st_size,flush=True)
