"""Check exact spin inequalities for frees in the central square of the 28-anchor grid."""
import sys,json
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations

def solve(A,b):
 m=len(b);M=[[F(a) for a in row]+[F(t)] for row,t in zip(A,b,strict=True)]
 for j in range(m):
  p=next(i for i in range(j,m) if M[i][j]);M[j],M[p]=M[p],M[j];M[j]=[x/M[j][j] for x in M[j]]
  for i in range(m):
   if i!=j:
    a=M[i][j];M[i]=[z-a*v for z,v in zip(M[i],M[j])]
 return [r[-1] for r in M]

def check(path,geom_dir):
 sys.path.insert(0,str(geom_dir));from weights import geometric_weights,key
 z=json.loads(path.read_text()); modes=z['steps'];G=z['grid'];g0=z['grid0'];c0=z['p0'];n=14; center=(len(G)-2)//2;center0=(len(g0)-2)//2;coeff0=geometric_weights(n,g0)[0];idx={k:i for i,k in enumerate(sorted(coeff0))};p={k:F(c0[idx[key(n,k,center0,center0,len(g0)-1)]],z['T0']) for k in range(1,n)}
 coeff=geometric_weights(2*n,G)[0];goals=[F(coeff[key(2*n,k,center,center,len(G)-1)],128*(2*n)**2) for k in modes];cols=[];avg=[]
 for vec in z['tests']:
  D=z['Q'];assert len(vec)==2*n and max(a*a+b*b for a,b in vec)<=D**2
  q=[F(0) for k in modes];old=F(0)
  for i,j in combinations(range(2*n),2):
   a,b=vec[i];u,v=vec[j];d=F(a*v-b*u,D**2);k=j-i
   if k%2==0:old+=p[k//2]*d/2
   else:
    s=min(k,2*n-k)
    if s in modes:q[modes.index(s)]+=d
  cols.append(q);avg.append(old)
 mult=solve(list(zip(*cols)),goals)
 # Reversing every odd vector flips each column while preserving the base value.
 assert all(i<1 for i in avg)
 U=sum(abs(c)*(1-q) for c,q in zip(mult,avg,strict=True));cost=sum(abs(c)*old for c,old in zip(mult,avg,strict=True));assert U==F(z['increment']);B=F(z['base']);assert B>=cost
 print(len(modes),'new coefficients, increment <=',float(U*F(355,113)**2),'total including freely chosen 0<=lambda<=1 <=',float((U+B)*F(355,113)**2))
 return U,B
if __name__=='__main__': check(Path(sys.argv[1]),Path(sys.argv[2]))
