"""Independent boundary quadrature in one dimension; all arithmetic is integral."""
import json
import sys
from bisect import bisect_right
from pathlib import Path
from fractions import Fraction

def orbit(n,m,k,u,v):
    todo=[(k,u,v)]
    done=set()
    while todo:
        triple=todo.pop()
        if triple in done:
            continue
        done.add(triple)
        k,u,v=triple
        todo.extend(((k,v,u),(k,m-1-u,m-1-v),(n-k,v,m-1-u)))
    return min(done)

def boundary_action(path):
    z=json.loads(path.read_text())
    n=z['n']
    g=z['grid']
    m=len(g)-1
    bins=list(zip(g,g[1:]))
    table={}
    used=set()
    for k in range(1,n):
        for u,(a,b) in enumerate(bins):
            for v,(c,d) in enumerate(bins):
                # Pairwise intersections of open intervals under the four distance inequalities.
                if max(a-d,c-b)<8*k and max(a+c,-b-d)<8*(n-k):
                    t=orbit(n,m,k,u,v)
                    used.add(t)
                    table[k,u,v]=t
    weights=dict(zip(sorted(used),z['p'],strict=True))
    grid2=[2*t for t in g]
    period=16*n
    trace=[4*n-min(t,period-t) for t in range(period)]
    total=0
    for k in range(1,n):
        prefix={}
        w={}
        for v in range(m):
            running=0
            for u,(a,b) in enumerate(bins):
                w[u,v]=weights.get(table.get((k,u,v)),0)
                prefix[u,v]=running
                running+=2*(b-a)*w[u,v]
        for t in range(period):
            i0=trace[t]
            i1=trace[(t+1)%period]
            j0=trace[(t-8*k)%period]
            j1=trace[(t+1-8*k)%period]
            u=bisect_right(grid2,i0+i1)-1
            v=bisect_right(grid2,j0+j1)-1
            twice_primitive=prefix[u,v]+(i0+i1-2*g[u])*w[u,v]
            total+=(n-k)*twice_primitive*(j1-j0)
    rho=Fraction(total,128*n*n*z['T'])
    assert rho==Fraction(z['rho'])
    print('Direct boundary integral',n,rho)
    return rho
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Verification uses assertions.')
    for name in sys.argv[1:]:
        boundary_action(Path(name))
