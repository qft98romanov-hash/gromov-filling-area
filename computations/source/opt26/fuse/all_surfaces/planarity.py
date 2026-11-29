"""Exact rank-two check for unsigned circle-filling SOC certificates."""
from itertools import combinations,product
from math import isqrt

SCALE = 10**6

def cosine_interval(weight, t, budget, divisor=1):
    # 4t(s-weight/(2t))² ≤ budget/divisor, s=|sin(θ_i−θ_j)|.
    # Enclose s to one unit at the working scale, then enclose cos(2Δ)=1−2s².
    scale=SCALE
    num=budget*t*scale**2
    root=isqrt(num//divisor)
    if root*root*divisor<num:root+=1
    lo=max(0,(weight*scale-root)//(2*t))
    hi=min(scale,(weight*scale+root+2*t-1)//(2*t))
    if lo>hi:return None
    return scale-(2*hi*hi+scale-1)//scale,scale-(2*lo*lo)//scale

def positive_minor(a,b,c):
    # The determinant is concave in each entry separately.
    return all(SCALE**3+2*x*y*z-SCALE*(x*x+y*y+z*z)>0 for x,y,z in product(a,b,c))

def incompatible(bounds,edges):
    if any(b is None for b in bounds):return True
    n=max(v for _,v in edges)+1
    for r in range(n):
        xs=[];ys=[]
        for i in range(n):
            a,b=(SCALE,SCALE) if r==i else bounds[edges[min(i,r),max(i,r)]]
            xs.append((a,b))
            near=0 if a<=0<=b else min(abs(a),abs(b));far=max(abs(a),abs(b))
            hi=SCALE**2-near**2;root=isqrt(hi)
            ys.append((isqrt(SCALE**2-far**2),root+int(root**2<hi)))
        graph=[[] for _ in range(n)]
        for (i,j),k in edges.items():
            if r in (i,j):continue
            xproducts=[x*y for x,y in product(xs[i],xs[j])]
            lo,hi=min(xproducts),max(xproducts)
            yl=ys[i][0]*ys[j][0]; yu=ys[i][1]*ys[j][1]
            a,b=bounds[k]
            same=(lo+yl<=b*SCALE and hi+yu>=a*SCALE)
            opp=(lo-yu<=b*SCALE and hi-yl>=a*SCALE)
            if not same and not opp:return True
            if same!=opp:graph[i].append((j,opp));graph[j].append((i,opp))
        labels={}
        for i in range(n):
            if i in labels:continue
            stack=[i];labels[i]=False
            while stack:
                u=stack.pop()
                for v,sign in graph[u]:
                    wanted=labels[u]^sign
                    if v in labels:
                        if labels[v]!=wanted:return True
                    else:labels[v]=wanted;stack.append(v)
    return any(positive_minor(bounds[edges[i,j]],bounds[edges[i,k]],bounds[edges[j,k]]) for i,j,k in combinations(range(n),3))

def check_profile(weights,tau,diag,edges,goal,split=True):
    # 4 Σ t_e(s_e−p_e/(2t_e))² ≤ sum(d)+2sum(t)+sum(p²/t)−4goal.
    excess=sum(diag)+2*sum(tau)+sum((p*p+t-1)//t for p,t in zip(weights,tau))-4*goal
    if excess<=0:return True
    edge_ids={edge:i for i,edge in enumerate(edges)}
    allbounds=[cosine_interval(p,t,excess) for p,t in zip(weights,tau)]
    if incompatible(allbounds,edge_ids):return True
    if not split:return False
    # At most one summand can consume more than half of the total budget.
    narrow=[cosine_interval(p,t,excess,2) for p,t in zip(weights,tau)]
    if not incompatible(narrow,edge_ids):return False
    for e in range(len(weights)):
        old=narrow[e];narrow[e]=allbounds[e]
        feasible=not incompatible(narrow,edge_ids)
        narrow[e]=old
        if feasible:return False
    return True
