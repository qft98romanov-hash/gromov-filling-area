from collections import defaultdict
from fractions import Fraction as Q

def clip(poly, a, b, c):
    result = []
    if not poly: return result
    point = poly[-1]
    distance = a*point[0] + b*point[1] - c
    for next_point in poly:
        next_distance = a*next_point[0] + b*next_point[1]-c
        if (distance <= 0) != (next_distance <= 0):
            alpha=distance/(distance-next_distance)
            result.append(tuple(u+alpha*(v-u) for u,v in zip(point,next_point)))
        if next_distance<=0: result.append(next_point)
        point,distance=next_point,next_distance
    return result

def cell_area(grid,n,k,a,b):
    l,u=grid[a:a+2]; v,w=grid[b:b+2]
    # Test four possible separating axes; mesh is inside [-n/2,n/2].
    if l-w>=k or v-u>=k or l+v>=n-k or -u-w>=n-k: return 0
    p=[(l,v),(u,v),(u,w),(l,w)]
    for a0,b0,c in [(1,-1,k),(-1,1,k),(1,1,n-k),(-1,-1,n-k)]:
        p=clip(p,a0,b0,c)
    return sum(x*yy-y*xx for (x,y),(xx,yy) in zip(p,p[1:]+p[:1]))/2

def key(n,N,k,a,b):
    u,v=N-1-a,N-1-b
    return min((k,a,b),(k,b,a),(k,u,v),(k,v,u),
               (n-k,b,u),(n-k,u,b),(n-k,v,a),(n-k,a,v))

def setup(n,grid):
    N=len(grid)-1
    cellkeys={}
    weights=defaultdict(Q)
    for k in range(1,n):
        for a in range(N):
            for b in range(N):
                area=cell_area(grid,n,k,a,b)
                if area:
                    rep=key(n,N,k,a,b)
                    cellkeys[k,a,b]=rep
                    weights[rep]+=(n-k)*area
    assert sum(weights.values())==Q(n*n*(n*n-1),6)
    return cellkeys,weights
