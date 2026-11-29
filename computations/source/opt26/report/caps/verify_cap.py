import os,sys,json,bisect
from pathlib import Path
from fractions import Fraction
from itertools import combinations
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'oriented'))
from weights import geometric_weights,key
import verify
exact_schur=getattr(verify, "exact_schur", verify.witness)
Q=10**12

def get_boundary(src):
 z=json.loads(Path(src).read_text()); n=z['n'];grid=z['grid'];T=z['T']
 assert all(x%8==0 for x in grid)
 keys={k:i for i,k in enumerate(sorted(geometric_weights(n,grid)[0]))}
 labs=[bisect.bisect_right(grid,4*n-abs(8*i-4))-1 for i in range(n)]
 edges=[z['p'][keys[key(n,j-i,labs[i],labs[j],len(grid)-1)]] for i,j in combinations(range(n),2)]
 return z,edges

def check(src,cappath):
 z,edges=get_boundary(src);n=z['n'];T=z['T']
 data=json.loads(Path(cappath).read_text());co,d=data['c'],data['d'];lam=data.get('lambda',Q)
 assert 0<=lam<=Q
 assert len(co)==n and len(d)==n+1 and sum(d)<=Q
 weights=[];idx=0
 for i,j in combinations(range(n+1),2):
  if j==n:weights.append(-co[i]*T)
  else:weights.append(edges[idx]*lam);idx+=1
 assert exact_schur(n+1,range(len(weights)),weights,[v*T for v in d])
 extra=Fraction(sum(co)-2*co[0],Q)
 rho=Fraction(z['rho'])*Fraction(lam,Q)+extra/(2*n)
 return extra,rho

def check_local_lower_bound(src,vectorpath):
 z,edges=get_boundary(src);n=z['n'];T=z['T']
 data=json.loads(Path(vectorpath).read_text());q=data['Q'];v=data['v']
 assert q>0 and len(v)==n and all(x*x+y*y<=q*q for x,y in v)
 value=sum(w*(v[i][0]*v[j][1]-v[i][1]*v[j][0]) for w,(i,j) in zip(edges,combinations(range(n),2)))
 return Fraction(abs(value),T*q*q)

if __name__ == "__main__":
    print("local contribution and final coefficient of pi^2", *check(*sys.argv[1:]))
