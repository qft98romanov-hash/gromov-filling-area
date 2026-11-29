"""Upper bound for *all* band-one n=112 pair weights extending the fixed n=56 parent, including an inheritance discount in [0,1]."""
import json,sys
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
try:
 from geom import levels
except ImportError:
 sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'opt26'/'fuse'/'oriented'));from geom import levels

def check(parentpath,outputpath,ceiling):
 parent=json.loads(Path(parentpath).read_text());graph=json.loads(Path(outputpath).read_text());ck=json.loads(Path(ceiling).read_text());n=112;T=parent['T'];S,Q=ck['S'],ck['Q'];assert n==2*parent['n'] and S==10**10 and Q>0
 w,rows,inh,free=levels(parent,n,graph['grid'],1);K=len(free);ix={c:j for j,c in enumerate(free)};old={i:(0 if j is None else parent['p'][j]) for i,j in inh};N=128*n*n;res=[F(w[c],N) for c in free]+[F(sum(w[c]*v for c,v in old.items()),N*2*T)];tot=0
 # The unit-disk test with a single nonzero coordinate pair gives |p_c|≤1 for every new coefficient.
 assert set(free)<=set(v for row in rows for v in row)
 for ri,vec,y in ck['rows']:
  assert 0<=ri<len(rows) and len(vec)==n and type(y) is int and y>=0 and all(type(x) is int and type(z) is int and x*x+z*z<=S for x,z in vec)
  acc=[0]*(K+1)
  for ((x,z),(u,v)),c in zip(combinations(vec,2),rows[ri],strict=True):
   det=x*v-z*u
   if c in ix:acc[ix[c]]+=det
   else:acc[-1]+=old[c]*det
  for i in range(K):res[i]-=F(y*acc[i],Q*S)
  res[-1]-=F(y*acc[-1],2*T*Q*S);tot+=y
 bound=F(tot,Q)+sum(map(abs,res[:-1]))+max(0,res[-1]);print('retarget',float(bound)*3.141592653589793**2,flush=True);print(len(ck['rows']),'rational tests, fixed-parent n112 supremum/π² is at most',bound,flush=True);return bound
if __name__=='__main__':check(*sys.argv[1:])
