"""Exact rational checker. Usage: python verify.py certificate.json.
The checker reconstructs the geometry, all witnesses and the final rational bound.
"""
import json,sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from geom import profiles, levels

def positive(matrix):
    """Bareiss leading principal minors, with a positive previous pivot."""
    M=[row.copy() for row in matrix]
    previous=1
    for i in range(len(M)):
        pivot=M[i][i]
        if pivot<=0:return False
        for j in range(i+1,len(M)):
            for k in range(j,len(M)):
                value,rem=divmod(M[j][k]*pivot-M[j][i]*M[i][k],previous)
                assert rem==0
                M[j][k]=M[k][j]=value
        previous=pivot
    return True

def exact_schur(n, ids, weights, diagonal):
    """Integer lower rounding bound on every Hermitian Schur complement.

    The upper triangle stores real and imaginary parts. At pivot p>0, both
    components of each correction are rounded down, making the off-diagonal
    error smaller than sqrt(2). Subtracting 2n from every remaining diagonal
    makes the difference (exact minus stored) diagonally dominant and PSD.
    The new integer matrix is consequently a Loewner lower bound for the
    true Schur complement. Positivity of all pivots proves H positive.
    """
    scale=1<<36
    real=[[0]*n for _ in range(n)]
    imag=[[0]*n for _ in range(n)]
    for i,d in enumerate(diagonal):
        real[i][i]=2*d*scale
    for index,(i,j) in zip(ids,combinations(range(n),2)):
        imag[i][j]=weights[index]*scale
    for i in range(n):
        pivot=real[i][i]
        if pivot<=0: return False
        for j in range(i+1,n):
            a,b=real[i][j],imag[i][j]
            if a or b:
                for k in range(j,n):
                    c,d=real[i][k],imag[i][k]
                    real[j][k]-=(a*c+b*d)//pivot
                    imag[j][k]-=(a*d-b*c)//pivot
            real[j][j]-=2*n
    return True

# Optional compiled verifier with explicitly bounded signed integer arithmetic.
import ctypes
try:
    _speedup=ctypes.CDLL(str(Path(__file__).resolve().parent/'libfastcheck.so')).verify_hermitian
    _speedup.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_int64)]
    _speedup.restype=ctypes.c_int
except OSError:
    _speedup=None

def witness(n,ids,weights,diagonal):
    if _speedup is None:return exact_schur(n,ids,weights,diagonal)
    edges=[weights[i] for i in ids]
    diag=[2*d for d in diagonal]
    bits=max(abs(x).bit_length() for x in edges+diag)
    shift=bits-48
    def normalize(v):return v>>shift if shift>=0 else v<<(-shift)
    e=(ctypes.c_int64*len(edges))(*(normalize(x) for x in edges))
    d=(ctypes.c_int64*n)(*(normalize(x) for x in diag))
    # C++ subtracts 2n from the initial diagonal as well. This compensates
    # every real/imaginary round-off of the common positive scaling.
    return bool(_speedup(n,e,d)) or exact_schur(n,ids,weights,diagonal)

def verify(path):
    # Verify coarser levels first. Holding all three unrelated sets of profile tuples
    # simultaneously uses several times more memory than a single level requires.
    c=json.loads(Path(path).read_text())
    parent=None
    if 'parent' in c:
        parent_path=Path(path).parent/c['parent']
        del c
        verify(parent_path)
        from geom import _profiles
        _profiles.cache_clear()
        c=json.loads(Path(path).read_text())
        parent=json.loads(parent_path.read_text())
        parent.pop('d')
    n=c['n']; keys,weight,patterns=profiles(n,c['grid'],c.get('band'))
    if parent is not None:
        w,pats,inh,new=levels(parent,n,c['grid'],c['band'])
        assert pats==patterns and w==weight
        if c.get('joint'):
            assert c['T']==parent['T']
        else:
            assert c['rnum']>=0 and 2*parent['T']*c['rnum']<=c['T']
        for i,j in inh:
            if c.get('joint'):
                assert 2*c['p'][i] == (0 if j is None else parent['p'][j])
            else:
                assert c['p'][i] == (0 if j is None else c['rnum']*parent['p'][j])
    p=c['p']; d=c['d']; T=c['T']
    assert type(T) is int and T>0 and len(p)==len(keys) and len(d)==len(patterns)
    assert all(type(value) is int for value in p)
    for row,pattern in zip(d,patterns):
        assert len(row)==n and sum(row)<=T
        assert all(type(value) is int and value>0 for value in row)
        assert witness(n,pattern,p,row)
    rho=Fraction(sum(m*q for m,q in zip(weight,p)),128*n*n*T)
    assert str(rho)==c['rho']
    print(n,len(patterns),rho,"times pi²")
    return rho
if __name__=='__main__': verify(sys.argv[1])
