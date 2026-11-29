"""Rational verification of a uniform improvement in the central region for the archived area certificate."""
from pathlib import Path
from fractions import Fraction as F
import sys,json
ROOT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'opt26'/'report'
sys.path.insert(0,str(ROOT/'oriented'))
from geom import profiles
from verify import exact_schur
z=json.loads((ROOT/'optimized-L0.json').read_text());n=z['n'];T=z['T'];k,w,pat=profiles(n,z['grid']);best=F(0)
for eps in [F(1,56000),F(1,57000),F(1,60000)]:
 u,v=eps.numerator,eps.denominator
 p=[v*x for x in z['p']]
 if all(sum(d)<=T and exact_schur(n,s,p,[(v-u)*x for x in d]) for d,s in zip(z['d'],pat,strict=True)):
  best=eps;break
assert best>0
print('All',len(pat),'base patterns have fractional central margin at least',best)
# Rational lower bound on 16/pi*(1-2sin(pi/28))^2 via pi<355/113 and sin(x)<=x.
pi_up=F(355,113);core=16/pi_up*(1-pi_up/14)**2; assert core>3
print('Area(core) >=',core, 'additional universal area >',best*core,'=',float(best*core))
