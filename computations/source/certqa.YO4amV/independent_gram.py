import json,sys
from pathlib import Path
from itertools import combinations
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'oriented'))
from geom import profiles
from typing import Sequence

# Exact products: upper and lower 25-bit limbs, each accumulator is below 2^63.
def prod(left,right):
    assert left.shape[1] <= 57 and right.shape[1] <= 57
    assert np.all(np.abs(left) < (1<<48)) and np.all(np.abs(right) < (1<<48))
    high=1<<25
    a,b=np.divmod(left,high); c,d=np.divmod(right,high)
    return ((a@c.T).astype(object)*high+(a@d.T+b@c.T).astype(object))*high+(b@d.T).astype(object)

def certify(n,edge,diag):
    h=np.zeros((n,n),dtype=object); k=h.copy()
    for i,d in enumerate(diag): h[i,i]=d
    for (i,j),w in zip(combinations(range(n),2),edge): k[i,j]=w; k[j,i]=-w
    unit=1<<max(map(int,diag)).bit_length()
    a=(np.asarray(h,dtype=float)+1j*np.asarray(k,dtype=float))/unit
    eig=np.linalg.eigvalsh(a)[0]
    l=np.linalg.cholesky(a-np.eye(n)*(eig*.70))
    q=1<<47
    x=np.rint(l.real*q).astype(np.int64); y=np.rint(l.imag*q).astype(np.int64)
    # Exact H - L L* up to multiplication by q^2.
    R=h*(q*q) - (prod(x,x)+prod(y,y))*unit
    Y=prod(y,x); S=k*(q*q)-(Y-Y.T)*unit
    diag=np.diag(R)
    # Strict real Hermitian diagonal dominance implies positive definiteness;
    # l1 norm on Gaussian integers is an upper bound for Euclidean modulus.
    assert np.all(2*diag > np.sum(np.abs(R)+np.abs(S),axis=1)),(n,eig)
def run():
    for f in sorted((Path(__file__).parent/'oriented').glob('joint_fixed-L?.json')):
        v=json.loads(f.read_text()); n=v['n']; patterns=profiles(n,v['grid'],v.get('band'))[2]
        for ids,d in zip(patterns,v['d'],strict=True):
            certify(n,[v['p'][i] for i in ids],[2*x for x in d])
        print(n,len(patterns),'Gram+diagonal dominance exact',flush=True)
    sys.path.insert(0,str(Path(__file__).parent/'caps')); from verify_cap import get_boundary
    v,ed=get_boundary(f); n=v['n']; c=json.loads((f.parent.parent/'caps'/'joint_fixed_cap.json').read_text());it=iter(ed)
    edge=[(-c['c'][i]*v['T'] if j==n else next(it)*c['lambda']) for i,j in combinations(range(n+1),2)]
    certify(n+1,edge,[2*x*v['T'] for x in c['d']])
    print('cap Gram+diagonal dominance exact',flush=True)
run()

