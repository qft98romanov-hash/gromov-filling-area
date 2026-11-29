"""Tiny exact normalization gain from unused positivity of archived witnesses."""
import json,sys
from fractions import Fraction
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'oriented'))
from geom import profiles
from verify import exact_schur
dst=base/'tightened';dst.mkdir(exist_ok=True)
for level in range(3):
 c=json.loads((base/'oriented'/f'joint_fixed-L{level}.json').read_text())
 T=c['T'];n=c['n']
 keys,weights,patterns=profiles(n,c['grid'],c.get('band'))
 if level==2:
  for index,subtract in [(7,4),(8,1)]:
   c['d'][index]=[x-subtract for x in c['d'][index]]
   assert exact_schur(n,patterns[index],c['p'],c['d'][index])
 c['T']=T-224
 assert all(sum(row)<=c['T'] for row in c['d'])
 c['rho']=str(Fraction(sum(w*p for w,p in zip(weights,c['p'])),128*n*n*c['T']))
 (dst/f'joint_fixed-L{level}.json').write_text(json.dumps(c,separators=(',',':')))
 print(n,c['rho'])
