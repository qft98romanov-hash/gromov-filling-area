"""Pure integer verifier for the fixed midpoint-column SDP upper bound.

No numerical linear algebra is used.  If G=(R+iI)/Q, then GG* is PSD.  For
H=diag(d)+i/2 [[W,-c],[c^T,0]] PSD with sum(d)<=1, positivity of tr(GG*H)
and |c_i|<=1 gives the certified upper bound on a.c.
"""
from fractions import Fraction
from pathlib import Path
import json
import sys
from source_data import check_source

def verify(path):
    s = json.loads(Path(path).read_text(encoding='utf-8'))
    check_source(s)
    n = s['n']
    den = s['norm_denominator']
    Q = s['gram_denominator']
    assert type(n) is int and n == 96
    assert type(den) is int and den == 80331904
    assert type(Q) is int and Q > 0
    R, I = s['gram_real'], s['gram_imag']
    assert len(R) == len(I) == n+1
    assert all(len(r) == n+1 and all(type(x) is int for x in r) for r in R+I)
    a = s['objective_signs']
    assert a == [-1] + [1]*(n-1)
    w = s['weight_numerators']
    assert len(w) == n*(n-1)//2 and all(type(x) is int for x in w)
    diag = [sum(x*x + y*y for x,y in zip(r,t)) for r,t in zip(R,I)]
    def imag(i,j):
        return sum(I[i][k]*R[j][k] - R[i][k]*I[j][k] for k in range(n+1))
    residual = sum(abs(a[i]*Q*Q - imag(i,n)) for i in range(n))
    weighted = 0
    p = 0
    for i in range(n):
        for j in range(i+1,n):
            weighted += w[p]*imag(i,j)
            p += 1
    upper = Fraction(den*(max(diag)+residual)+weighted, den*Q*Q)
    assert upper == Fraction(s['upper_score'])
    assert upper < Fraction('0.0022476074')
    print('Verified fixed-column SDP upper score:', upper)
    print('Strict rational display bound: score < 0.0022476074')
    return upper

if __name__ == '__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('midpoint_dual_exact.json'))
