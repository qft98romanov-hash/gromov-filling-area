"""Exact disk-vector obstruction for scaling the fixed midpoint column.

This is an upper bound for the true disk norm, not only its SDP relaxation.
"""
from pathlib import Path
from fractions import Fraction as F
import json
import sys
from source_data import check_source

def verify(path):
    s=json.loads(Path(path).read_text(encoding='utf-8'))
    check_source(s, require_column=True)
    n=s['n']; q=s['vector_denominator']; v=s['vectors']
    assert n==96 and type(q) is int and q>0 and len(v)==n+1
    assert all(len(t)==2 and all(type(x) is int for x in t) for t in v)
    assert all(x*x+y*y<=q*q for x,y in v)
    assert s['norm_denominator']==80331904 and len(s['weight_numerators'])==n*(n-1)//2
    assert len(s['c'])==n and type(s['Q']) is int and s['Q']>0
    def det(i,j):return v[i][0]*v[j][1]-v[i][1]*v[j][0]
    value=0; k=0
    for i in range(n):
        for j in range(i+1,n):
            value+=s['weight_numerators'][k]*det(i,j); k+=1
    base=F(value,s['norm_denominator']*q*q)
    column=F(-sum(s['c'][i]*det(i,n) for i in range(n)),s['Q']*q*q)
    assert column>0
    upper=(1-base)/column
    assert base==F(s['base_action']) and column==F(s['column_action'])
    assert upper==F(s['upper_alpha'])
    assert upper<F('8.005741')
    print('Verified disk-norm ray obstruction: alpha <=',upper)
    print('Strict rational display bound: alpha < 8.005741')
    return upper

if __name__=='__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('midpoint_ray_upper_tight.json'))
