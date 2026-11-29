"""Integer verification for the neutral probability distribution."""
from fractions import Fraction
from pathlib import Path
import json,sys
f=json.loads(Path(sys.argv[1]).read_text());r=f['xscale'];q=Fraction(f['q']);pr=list(map(Fraction,f['probabilities']));a=f['labels'];g=f['grid_ticks'];X=f['profiles'];n=f['n'];assert len(a)==n==14 and len(pr)==len(X) and sum(pr)==1 and min(pr)>0
tot=[Fraction(0) for _ in range(n)]
for v,w in zip(X,pr):
    assert len(v)==n
    assert all(g[k]*r<8*x<g[k+1]*r for k,x in zip(a,v))
    ends=v[1:]+[-v[0]]
    for j,(x,y) in enumerate(zip(v,ends)):
        h=abs(x-y)
        assert h<r and h*q.denominator!=r*q.numerator
        tot[j]+=w*(h*q.denominator<r*q.numerator)
assert tot==[q]*n
print('verified',len(X),'profiles, every marginal equals',q)
