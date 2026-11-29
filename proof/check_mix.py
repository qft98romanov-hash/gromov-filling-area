"""Check an 803-coefficient dual certificate that controls all later dyadic midpoint corrections."""
from pathlib import Path
from fractions import Fraction as F
import sys,itertools
from check_full import check,stream_certificate

def check_reservation(path):
 head,rows=stream_certificate(path);assert head.get('extra_cap') is True and not head.get('fixed_p');mix=head['tail_mix']
 key=lambda vec:tuple((a,b) for a,b in vec)
 def sector(vec):
  if len(vec)!=57:return None
  h=vec[56][0]
  if h not in (-80000,80000):return None
  sign=[-1]+[1]*55+[h//80000]
  if any(a!=80000*s or abs(b)>60000 for (a,b),s in zip(vec,sign,strict=True)):return None
  return int(h>0)
 mass=[0,0]
 if mix=='convex':want=None
 else:
  v=mix['vectors'];assert len(v)==2 and [sector(q) for q in v]==[0,1];want={key(q) for q in v}
 for lev,ix,labs,vec,yy in rows:
  if lev!=3:continue
  a=sector(vec)
  if a is not None and (want is None or key(vec) in want):mass[a]+=yy
 assert min(mass)*8064>=25*10**11
 return [F(v,10**11) for v in mass]

if __name__=='__main__':
 path=Path(sys.argv[1]);u=check(path,Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent/'oriented')
 print('reserved phase masses',*[str(q) for q in check_reservation(path)])
 upper=u*F(355,113)**2;print('same strict upper for every subsequent dyadic depth',upper,float(upper),'below 6.2',upper<F(31,5))
