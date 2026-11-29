"""Certify a bound on the best result of any single cap at fixed base weights."""
import json,sys
from fractions import Fraction
from itertools import combinations
from math import isqrt
from pathlib import Path
from verify_branch import get_boundary

def check(basefilename,filename):
    base,edges=get_boundary(basefilename);case=json.loads(Path(filename).read_text())
    n=base['n'];T=base['T'];unit=case['unit'];t=case['t_num'];e=case['offset']
    assert type(unit)==int and type(t)==int and 0<t<=unit
    assert len(e)==n and all(type(a)==int for a in e)
    sigma=[-1]+[1]*(n-1); action=Fraction(0)
    for side in [-1,1]:
        x=[t*s+side*v for s,v in zip(sigma,e)]
        assert all(abs(a)<=unit for a in x)
        row=[0]*n
        for (i,j),w in zip(combinations(range(n),2),edges,strict=True):
            row[i]-=x[j]*w
            row[j]+=x[i]*w
        y=[(1 if w>=0 else -1)*isqrt(unit**2-a*a) for a,w in zip(x,row)]
        assert all(a*a+b*b<=unit*unit for a,b in zip(x,y))
        action+=Fraction(sum(a*b for a,b in zip(row,y)),2*T*unit**2)
    t=Fraction(t,unit);base_value=Fraction(base['rho'])
    # This gives a ceiling even if 0 <= lambda <= 1 is freely optimized.
    assert base_value>=action/(2*n*t)
    cap_ceiling=(1-action)/t
    total=base_value+cap_ceiling/(2*n)
    assert total==Fraction(case['rho'])
    return cap_ceiling,total
if __name__=='__main__': print(*check(*sys.argv[1:]),sep='\n')
