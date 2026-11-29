"""Certify nested opposite quarter-caps with unrestricted parent and child columns."""
import json,sys
from pathlib import Path
from itertools import combinations
from fractions import Fraction
capdir=Path(__file__).resolve().parents[2]/'opt26'/'cap';sys.path.insert(0,str(capdir))
from verify_branch import DIRECTIONS,positive,get_boundary

def verify(basefile,capfile):
 base,weights=get_boundary(basefile);data=json.loads(Path(capfile).read_text());n=base['n'];T=base['T'];Q=data['Q'];m=n+2;p=data['parent_column'];c=data['child_column']
 assert len(p)==n and len(c)==n+1 and Q>0
 splits={tuple(z['path']):z['pair'] for z in data['splits']}; leaves={tuple(z['path']):z for z in data['leaves']};seen=set()
 def visit(path):
  assert path not in seen;seen.add(path)
  if path in splits:
   assert path not in leaves
   i,j=splits[path];assert 0<=i<j<n
   for ang in range(8):visit(path+(ang,))
   return
  leaf=leaves[path];d=leaf['d'];tau=leaf['t'];assert len(d)==m and len(tau)==len(path) and all(type(z) is int and z>=0 for z in d+tau)
  re=[[0]*m for _ in range(m)];im=[[0]*m for _ in range(m)];budget=1000*sum(d)
  for i in range(m):re[i][i]=2*T*d[i]
  for w,(i,j) in zip(weights,combinations(range(n),2),strict=True):im[i][j]=Q*w
  for i,a in enumerate(p):im[i][n]=-T*a
  for i,a in enumerate(c):im[i][n+1]=-T*a
  for k,(ang,u) in enumerate(zip(path,tau)):
   i,j=splits[path[:k]];a,b=DIRECTIONS[ang];re[i][j]-=u*T*a;im[i][j]-=u*T*b;budget-=u*(1306 if a and b else 923)
  assert budget<=1000*Q;positive(re,im)
 visit(());assert seen==set(splits)|set(leaves) and len(leaves)==1+7*len(splits)
 gain=Fraction(sum(p)-2*p[0],2*n*Q)+Fraction(c[-1],4*n*Q)
 return len(leaves),gain,Fraction(base['rho'])+gain
if __name__=='__main__':print(*verify(*sys.argv[1:]),sep='\n')
