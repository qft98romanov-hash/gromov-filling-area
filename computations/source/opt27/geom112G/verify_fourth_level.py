"""Reconstruct all boxes and prove matrix bounds for a 112-direction extension of a previously verified parent. Pass file and parent."""
import json,sys
from pathlib import Path
from fractions import Fraction
try:
 from geom import profiles, levels
 from verify import witness
except ImportError:
 p=Path(__file__).resolve().parents[2]/'opt26'/'fuse'/'oriented';sys.path.insert(0,str(p));from geom import profiles,levels;from verify import witness

def check(path,parentpath):
 z=json.loads(Path(path).read_text());p=json.loads(Path(parentpath).read_text());n=z['n'];T=z['T'];assert n==2*p['n']==112 and z['band']==1
 wg,pats,inh,new=levels(p,n,z['grid'],z['band'])
 assert z['parent']==Path(parentpath).name and 0<=2*p['T']*z['rnum']<=T
 assert len(wg)==len(z['p']) and all(type(x) is int for x in z['p'])
 for i,j in inh:assert z['p'][i]==(0 if j is None else z['rnum']*p['p'][j]);
 for pat,d in zip(pats,z['d'],strict=True):
  assert sum(d)<=T and len(d)==n and all(type(x) is int and x>0 for x in d) and witness(n,pat,z['p'],d)
 rho=Fraction(sum(v*w for v,w in zip(z['p'],wg,strict=True)),128*n*n*T);assert rho==Fraction(z['rho']);print('Certified',len(pats),'matrices of size',n,'and',len(new),'new coefficient classes. Multiplier of pi^2:',rho,flush=True)
if __name__=='__main__': check(*sys.argv[1:])
