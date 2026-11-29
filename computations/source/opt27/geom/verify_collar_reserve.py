"""Check uniform area integrand savings at the core of the archived calibration. Python 3.10+."""
import json,math,sys
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'opt26'/'report'
sys.path.insert(0,str(ROOT/'oriented'))
from geom import profiles
from verify import exact_schur

def certify(level,eps):
 z=json.loads((ROOT/f'optimized-L{level}.json').read_text());n=z['n'];T=z['T'];k,w,pat=profiles(n,z['grid'],z.get('band'));u,v=eps.numerator,eps.denominator; p=[v*x for x in z['p']]
 assert all(sum(d)<=T and exact_schur(n,s,p,[(v-u)*x for x in d]) for d,s in zip(z['d'],pat,strict=True));print(f'level {n}: {len(pat)} cell matrices certified with reserve {eps}',flush=True)

if __name__=='__main__':
 s14,s28=F(1,56000),F(1,57000);certify(0,s14);certify(1,s28)
 k14,k28=F(11,15),F(25,29);q=s28*k28**2+(s14-s28)*k14**2
 orig=F(json.loads((ROOT/'results.json').read_text())['lower']);rho=orig/(1-q)
 print('q',q,'new universal lower: (',rho,')*pi^2 =',float(rho)*math.pi**2,'raw gain',float(rho-orig)*math.pi**2)
