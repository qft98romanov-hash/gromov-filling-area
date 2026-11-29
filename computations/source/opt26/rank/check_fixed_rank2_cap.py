"""Exact method ceiling for the common scaling of archived coefficients."""
import json,sys
from pathlib import Path
from fractions import Fraction
from itertools import combinations
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'oriented'))
from geom import profiles
from weights import key
d=json.loads((base/'fixed_rank2_cap.json').read_text())
c=json.loads((base/d['source']).read_text())
n=c['n'];T=c['T'];Q=d['Q']
keys,weights,patterns=profiles(n,c['grid'],c.get('band'))
pat=patterns[d['pattern_index']]
assert list(pat)==d['pattern']
codes={k:i for i,k in enumerate(keys)};labels=d['labels']
assert tuple(codes[key(n,j-i,labels[i],labels[j],len(c['grid'])-1)] for i,j in combinations(range(n),2))==pat
# A strict interior point of E_n in this box, in grid units.
x=[Fraction(int(q)*99,100) for q in d['profile_grid_units']]
assert all(float(int(q))==q for q in d['profile_grid_units'])
for i in range(n):
 assert c['grid'][labels[i]]<x[i]<c['grid'][labels[i]+1]
 assert abs(x[(i+1)%n]*(-1 if i+1==n else 1)-x[i])<8
v=d['vector'];assert len(v)==n and all(a*a+b*b<=Q*Q for a,b in v)
num=sum(c['p'][k]*(v[i][0]*v[j][1]-v[i][1]*v[j][0]) for k,(i,j) in zip(pat,combinations(range(n),2)))
lower=Fraction(abs(num),T*Q*Q)
rho=Fraction(sum(m*p for m,p in zip(weights,c['p'])),128*n*n*T)
assert rho==Fraction(c['rho'])
assert lower==Fraction(d['norm_lower'])
ceiling=rho/lower
assert ceiling==Fraction(d['area_over_pi2_ceiling'])
print('Verified strict interior profile box, rational feasible disk vectors, and exact boundary action.')
print('Norm >=',lower)
print('Common-rescaling area certificate <=',ceiling,'times pi^2')
