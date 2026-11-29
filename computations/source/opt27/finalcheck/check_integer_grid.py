"""Second, walk-based construction of the last level, independent of box intersection tests.
Requires NumPy. Usage: python check_integer_grid.py bulk-L2.json.
"""
from itertools import combinations, permutations
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'oriented'))
from geom import profiles
from weights import geometric_weights,key

def canonical(labels,n,min0):
    s=tuple(labels)+tuple(n-1-v for v in labels)
    rev=s[::-1]
    return min((p+p)[j:j+n] for p in (s,rev) for j in range(2*n) if p[j]==min0)
def paths(n):
    classes=set()
    for r in [0,1]:
        events=(((k,1),) for k in range(n)) if r==0 else (
                tuple((p,1) for p in t) for t in combinations(range(n),3))
        def mismatches():
            yield from events
            if r==1:
                for j,k in permutations(range(n),2):
                    yield ((j,2),(k,1))
        for row in mismatches():
            cost=dict(row);a=[r]
            for t in range(n-1):
                a.append(a[-1]+1-cost.get(t,0))
            if min(a)<r or max(a)>n-1-r:
                continue
            assert a[-1]+1-cost.get(n-1,0)==n-1-r
            classes.add(canonical(a,n,r))
    return np.array(sorted(classes),dtype=np.uint8)
def check(path):
    z=json.loads(path.read_text());n=z['n'];g=z['grid']
    assert n==56 and z['band']==2 and g==list(range(-4*n,4*n+1,8))
    labels=paths(n)
    assert 12*len(labels)==n**3-10*n+24
    codes={t:i for i,t in enumerate(sorted(geometric_weights(n,g)[0]))}
    table=np.array([[[codes.get(key(n,k,u,v,n),0) for v in range(n)] for u in range(n)] for k in range(n)],dtype='uint16')
    i,j=np.triu_indices(n,1)
    pats=table[j-i,labels[:,i],labels[:,j]]
    order=np.lexsort(pats.T[::-1])
    d=sha256()
    for row in pats[order]:
        d.update(row.astype('>u2').tobytes())
    del pats
    h=sha256()
    for row in profiles(n,g,2)[2]:
        h.update(np.array(row,dtype='>u2').tobytes())
    assert d.digest()==h.digest()
    print('Integer walk and interval algorithms agree on',len(labels),'last-level patterns.',d.hexdigest())
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Verification uses assertions.')
    check(Path(sys.argv[1]))
