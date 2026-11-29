"""Verify a rational block of moment inequalities for the dyadic tail."""
import json,sys
from pathlib import Path
from fractions import Fraction as F

def check(path):
 d=json.loads(Path(path).read_text());k=d['K'];q=d['q'];Y=d['Y'];assert type(k) is int and k>0 and type(q) is int and q>0 and type(Y) is int and Y>0
 probs=d['rows'];moment=[[0]*(i+1) for i in range(k)];mass=0
 for yy,p in probs:
  assert type(yy) is int and yy>=0 and len(p)==k and all(type(x) is int and type(y) is int and x*x+y*y<=q*q for x,y in p)
  mass+=yy
  for h in range(k):
   for j in range(h+1):moment[h][j]+=yy*(q if j==0 else p[j-1][0])*p[h][1]
 block=F(mass,Y)+sum(abs(F(1,2**h)-F(r,Y*q*q)) for h,v in enumerate(moment) for r in v)
 whole=block/(1-F(1,2**k));assert str(block)==d['block'] and str(whole)==d['all'];return whole
if __name__=='__main__':
 s=check(sys.argv[1]);print('all-depth multiplier',s,'decimal',float(s))
 if len(sys.argv)>2:
  from check_full import stream_certificate
  head,_=stream_certificate(Path(sys.argv[2]));assert head.get('extra_cap') is True;U=F(355,113)**2*(F(head['exact'])+s/224)
  print('joint upper with n=112 tail',U,'decimal',float(U),'below 6.2',U<F(31,5))
