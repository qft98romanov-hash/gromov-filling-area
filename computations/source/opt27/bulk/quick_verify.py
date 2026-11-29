"""Check new rational weights given the same complete independently enumerated geometry established for M1/M2."""
from pathlib import Path
import sys,numpy as np,json
from fractions import Fraction
r=Path(__file__).resolve().parents[2]/'opt26/fuse/oriented';sys.path.insert(0,str(r));from verify import witness
from weights import key,geometric_weights
from bisect import bisect_right
for l in range(3):
 q=np.load(f'fine{l}.npz');g=q['grid'].tolist();n=int(q['n']);rr=q['rr'];oo=np.lexsort(rr.T[::-1]);w=q['weight'];keys=q['keys'];assert dict(zip(map(tuple,keys),map(int,w)))==geometric_weights(n,g)[0];good=q['den']!=1
 for direct in sys.argv[1:]:
  path=Path(direct)/f'bulk-L{l}.json';s=json.loads(path.read_text());p=s['p'];d=s['d'];T=s['T'];assert s['grid']==g and s['n']==n and len(d)==len(oo) and len(p)==len(keys)
  if l:
   prev=json.loads((Path(direct)/s['parent']).read_text());pg=prev['grid'];pc={tuple(t):i for i,t in enumerate(np.load(f'fine{l-1}.npz')['keys'])}
   for ix,(k,u,v) in enumerate(keys):
    if min(g[u],g[v])<-4*n+16 or max(g[u+1],g[v+1])>4*n-16:continue
    def sub(a):return bisect_right([4*t for t in pg],g[a]+g[a+1])-1
    assert 2*p[ix]==(0 if k%2 else prev['p'][pc[key(n//2,k//2,sub(u),sub(v),len(pg)-1)]])
  for z,di in zip(oo,d):assert len(di)==n and min(di)>0 and sum(di)<=T and witness(n,rr[z],p,di)
  rho=Fraction(sum(int(a)*b for a,b in zip(w,p)),128*n*n*T);assert str(rho)==s['rho'];print(direct,n,len(rr),rho,float(rho)*np.pi**2,flush=True)
