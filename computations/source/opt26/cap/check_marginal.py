from optimize_cap import *
from weights import key, rectangle_intersection
grid=z['grid']; names,_,_=__import__('geom').profiles(n,grid,z['band'])
sp={a:i for i,a in enumerate(names)};m=len(grid)-1
mats=[]
for k in range(1,n):
    B=np.zeros((m,m))
    for a in range(m):
        for b in range(m):
            area=rectangle_intersection(n,k,grid[a],grid[a+1],grid[b],grid[b+1])
            if area:
                B[a,b]=area/128*z['p'][sp[key(n,k,a,b,m)]]/z['T']
    mats.append(B)
S=np.zeros((n,m))
for i,j in combinations(range(n),2):
    S[i]+=mats[j-i-1].sum(axis=1)
    S[j]+=mats[j-i-1].sum(axis=0)
print('marg',S.min(),S.max(), 'count negative', (S<0).sum(),S[0])
# marginal points throughout each segment: density is affine per cuts, exact extrema grid knot+ k.
print('grid',grid)
