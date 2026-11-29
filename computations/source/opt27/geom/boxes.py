"""Independent construction of the profile boxes for a signed disk calibration."""
from itertools import combinations
from weights import key, geometric_weights

from functools import lru_cache
def profiles(n,grid,band=None):
    return _profiles(n,tuple(grid),band)

@lru_cache(maxsize=4)
def _profiles(n, fixed_grid, band):
    grid=list(fixed_grid)
    assert n>=2 and grid==sorted(set(grid)) and grid==[-x for x in reversed(grid)]
    assert all(isinstance(x,int) for x in grid) and grid[0]==-4*n and grid[-1]==4*n
    if band is not None:
        assert 0 < band < n/2 and 4*n-8*band in grid
    weights, _ = geometric_weights(n, grid)
    keys = sorted(weights)
    codes = {x: i for i, x in enumerate(keys)}
    size = len(grid)-1
    pairs = list(combinations(range(n), 2))
    ids = [[[codes.get(key(n,k,u,v,size),-1) for v in range(size)] for u in range(size)] for k in range(n)]
    def compatible(k,u,v):
        l,h=grid[u:u+2]
        b,t=grid[v:v+2]
        return l-t < 8*k and b-h < 8*k and l+b<8*(n-k) and -h-t<8*(n-k)
    domains=[[sum(1<<v for v in range(size) if compatible(k,u,v)) for u in range(size)] for k in range(n)]
    full=(1<<size)-1
    labels=[0]*n
    patterns={}
    def extend(i,possible):
        for v in range(size):
            if not (possible[i]>>v)&1: continue
            if v<labels[0] or size-1-v<labels[0]: continue
            labels[i]=v
            if i+1<n:
                new=possible.copy()
                for j in range(i+1,n):
                    new[j]&=domains[j-i][v]
                    if not new[j]:break
                else: extend(i+1,new)
                continue
            cycle=tuple(labels+[size-1-t for t in labels])
            rev=cycle[::-1]
            # Q and reflection preserve the certified disk norm.
            least=min((c+c)[j:j+n] for c in (cycle,rev) for j in range(2*n))
            if least!=tuple(labels):continue
            patterns.setdefault(tuple(ids[j-i][labels[i]][labels[j]] for i,j in pairs),[]).append(tuple(labels))
    for root in range((size+1)//2):
        if band is not None and grid[root+1] > -4*n+8*band: continue
        labels[0]=root
        initial=[full]+[domains[i][root] for i in range(1,n)]
        extend(1,initial)
    assert all(-1 not in pattern for pattern in patterns)
    return keys,[weights[k] for k in keys],[patterns[k] for k in sorted(patterns)]

if __name__=='__main__':
    import sys
    n=int(sys.argv[1]); g=list(map(int,sys.argv[2].split(',')))
    keys,weights,patterns=profiles(n,g)
    print('keys, patterns:',len(keys),len(patterns))

import bisect
def levels(parent,new_n,grid,band):
    n=new_n; pg=parent['grid']; pn=parent['n']; assert n==2*pn and set(2*x for x in pg)<=set(grid)
    parent_keys=sorted(geometric_weights(pn,pg)[0])
    keys,weight,patterns=profiles(n,grid,band)
    parent_code={key:i for i,key in enumerate(parent_keys)}; N=len(grid)-1
    inherited=[]; new=[]
    for index,(k,u,v) in enumerate(keys):
        if min(grid[u],grid[v]) < -4*n+8*band or max(grid[u+1],grid[v+1])>4*n-8*band:
            new.append(index);continue
        if k%2: inherited.append((index,None));continue
        a=bisect.bisect_right([4*x for x in pg],grid[u]+grid[u+1])-1
        b=bisect.bisect_right([4*x for x in pg],grid[v]+grid[v+1])-1
        inherited.append((index,parent_code[key(pn,k//2,a,b,len(pg)-1)]))
    return weight,patterns,inherited,new

