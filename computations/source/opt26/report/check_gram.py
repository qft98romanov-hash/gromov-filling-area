"""Independent optional Gram-matrix check with an exact integer residual. Needs NumPy."""
import json
import sys
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'oriented'))
sys.path.insert(0, str(ROOT/'caps'))
from geom import profiles
from verify_cap import get_boundary
from verify_branch import DIRECTIONS

def product(left, right):
    # 25-bit limbs ensure that all individual matrix products fit signed int64.
    assert left.shape[1] <= 58 and right.shape[1] <= 58
    assert np.all(np.abs(left) < (1<<48)) and np.all(np.abs(right) < (1<<48))
    unit = 1 << 25
    a, b = np.divmod(left, unit)
    c, d = np.divmod(right, unit)
    return ((a@c.T).astype(object)*unit + (a@d.T+b@c.T).astype(object))*unit + (b@d.T).astype(object)

def check(real, imag):
    n = len(real)
    unit = 1 << max(int(t) for t in np.diag(real)).bit_length()
    a = (np.asarray(real,dtype=float)+1j*np.asarray(imag,dtype=float))/unit
    least = np.linalg.eigvalsh(a)[0]
    l = np.linalg.cholesky(a-np.eye(n)*(least*.70))
    q = (1<<55) if n==58 else (1<<47)
    x = np.rint(l.real*q).astype(np.int64)
    y = np.rint(l.imag*q).astype(np.int64)
    if n==58:
        x=x.astype(object); y=y.astype(object)
        gram=x@x.T+y@y.T; yx=y@x.T
    else:
        gram=product(x,x)+product(y,y); yx=product(y,x)
    residual = real*(q*q)-gram*unit
    skew = imag*(q*q)-(yx-yx.T)*unit
    diag = np.diag(residual)
    assert np.all(2*diag > np.sum(abs(residual)+abs(skew),axis=1)), (n,least)

def skew(n, seq):
    imag = np.zeros((n,n),dtype=object)
    for (i,j),v in zip(combinations(range(n),2),seq,strict=True):
        imag[i,j],imag[j,i]=v,-v
    return imag

def run():
    for level in range(3):
        path=ROOT/f'optimized-L{level}.json'
        z=json.loads(path.read_text()); n=z['n']
        pats=profiles(n,z['grid'],z.get('band'))[2]
        for row,diag in zip(pats,z['d'],strict=True):
            check(np.diag(np.asarray(diag,dtype=object)*2),skew(n,(z['p'][k] for k in row)))
        print(n,len(pats),'base matrices verified',flush=True)
    base,edge=get_boundary(path); cert=json.loads((ROOT/'lower_cap.json').read_text());n=base['n']; T=base['T'];Q=cert['Q'];splits={tuple(s['path']):s['pair'] for s in cert['splits']}
    child=json.loads((ROOT/'ancestor.json').read_text()); scale=child['Q']//Q
    for index,leaf in enumerate(cert['leaves']):
        re=np.diag(np.asarray(leaf['d'],dtype=object)*2*T);it=iter(edge)
        im=skew(n+1,(-T*cert['c'][i] if j==n else Q*next(it) for i,j in combinations(range(n+1),2)))
        path=tuple(leaf['path'])
        for depth,(angle,multiplier) in enumerate(zip(path,leaf['t'],strict=True)):
            i,j=splits[path[:depth]]; a,b=DIRECTIONS[angle]; re[i,j]=re[j,i]=re[i,j]-multiplier*T*a; im[i,j]-=multiplier*T*b;im[j,i]=-im[i,j]
        check(re,im)
        rc=np.zeros((n+2,n+2),dtype=object); ic=rc.copy()
        rc[:n+1,:n+1]=scale*re;ic[:n+1,:n+1]=scale*im
        rc[-1,-1]=2*T*child['new_diagonals'][index]
        for i,x in enumerate(child['child_column']): ic[i,-1]=-T*x;ic[-1,i]=T*x
        check(rc,ic)
    print(n+2,len(cert['leaves']),'quarter-point matrices verified',flush=True)
    print(n+1,len(cert['leaves']),'sector matrices verified',flush=True)

if __name__=='__main__':
    run()
