"""Pure integer upper certificate for every fixed midpoint column.

Scope: W is fixed to the 96-anchor boundary profile of the Elliott table. The
new 96 coefficients c are arbitrary. This bounds the LINEAR boundary increment
under the true disk norm, not only the Hermitian SDP. It does not by itself
bound the absolute signed-coarea numerator; the accompanying note proves a
separate bound for that numerator. These are limits on a certificate family,
not upper bounds on the area of an isometric filling.
"""
from pathlib import Path
from fractions import Fraction
import json,sys
from source_data import check_source

def verify(path):
    s=json.loads(Path(path).read_text(encoding='utf-8'));check_source(s);n=s['n'];den=s['norm_denominator']
    assert n==96 and den==80331904
    weights=s['weight_numerators'];assert len(weights)==n*(n-1)//2
    assert all(type(w) is int for w in weights)
    W=[[0]*n for _ in range(n)];k=0
    for i in range(n):
        for j in range(i+1,n):W[i][j]=weights[k];W[j][i]=-weights[k];k+=1
    perm=[1,0]+list(range(95,1,-1));sgn=[1,1]+[-1]*94
    assert all(W[i][j]==-sgn[i]*sgn[j]*W[perm[i]][perm[j]] for i in range(n) for j in range(n))
    # Reflection averaging c -> (c-Tc)/2 preserves both objective and norm.
    # Thus c0=-c1 and c_i=c_{97-i} may be assumed, giving 48 variables x_j.
    # The disk test with only one old vector and the new vector proves |x_j|<=1.
    M=s['mass_denominator'];D=s['vector_denominator']
    assert type(M) is int and M>0 and type(D) is int and D>0
    residual=[2*M*D*D]*48;constant=0
    for row in s['rows']:
        mass=row['mass'];v=row['vectors']
        assert type(mass) is int and mass>=0 and len(v)==n+1
        assert all(len(t)==2 and all(type(x) is int for x in t) for t in v)
        assert all(a*a+b*b<=D*D for a,b in v)
        def det(i,j):return v[i][0]*v[j][1]-v[i][1]*v[j][0]
        old=0;k=0
        for i in range(n):
            for j in range(i+1,n):old+=weights[k]*det(i,j);k+=1
        linear=[-det(i,n) for i in range(n)]
        red=[linear[1]-linear[0]]+[linear[i]+linear[97-i] for i in range(2,49)]
        constant+=mass*(den*D*D-old)
        for j,b in enumerate(red):residual[j]-=mass*b
    upper=Fraction(constant+den*sum(abs(x) for x in residual),M*den*D*D)
    assert upper==Fraction(s['upper_score'])
    assert upper<Fraction('0.04002995')
    print('Verified',len(s['rows']),'rational phase cuts for all fixed columns.')
    print('Exact upper score:',upper)
    if upper<Fraction('0.03730587'):
        print('Strict rational display bound: score < 0.03730587')
    else:
        print('Strict rational display bound: score < 0.04002995')
    return upper

if __name__=='__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('full_column_upper_refined_exact.json'))
