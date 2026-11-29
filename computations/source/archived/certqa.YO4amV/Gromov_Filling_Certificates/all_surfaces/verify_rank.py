"""Cross-check unsigned SOC calibrations independently from their optimizer.

Pair areas come from vertical trapezoids. All raw rooted boxes are included.
Positive definiteness is checked by reverse-index exact rational LDL.
"""
from planarity import check_profile
from bisect import bisect_right
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import json,sys

def pair_class(n,k,a,b,N):
    # Generate the orbit by group generators rather than an eight-entry lookup.
    seen=set(); stack=[(k,a,b)]
    while stack:
        x=stack.pop()
        if x in seen:continue
        seen.add(x); k1,i,j=x
        stack.extend(((k1,j,i),(k1,N-1-i,N-1-j),(n-k1,j,N-1-i)))
    return min(seen)

def trapezoid_area(n,k,x0,x1,y0,y1):
    # All lengths here are in eighths; return twice area in these units.
    upper=((0,y1),(1,8*k),(-1,8*(n-k)))
    lower=((0,y0),(1,-8*k),(-1,-8*(n-k)))
    cuts={Q(x0),Q(x1)}
    for (m,b),(p,q) in combinations(upper+lower,2):
        if m==p:continue
        x=Q(q-b,m-p)
        if x0<x<x1:cuts.add(x)
    def height(x):
        return max(0,min(m*x+b for m,b in upper)-max(m*x+b for m,b in lower))
    order=sorted(cuts); h=[height(x) for x in order]
    twice=sum((b-a)*(u+v) for a,b,u,v in zip(order,order[1:],h,h[1:]))
    assert twice.denominator==1
    return int(twice)

def get_geometry(n,g,band):
    N=len(g)-1; intervals=list(zip(g,g[1:])); keys=set();pair={}; weights={}
    for k in range(1,n):
        a_k=0
        for u,(l,h) in enumerate(intervals):
            for v,(b,t) in enumerate(intervals):
                area=trapezoid_area(n,k,l,h,b,t)
                if area:
                    rep=pair_class(n,k,u,v,N); pair[k,u,v]=rep;keys.add(rep)
                    weights[rep]=weights.get(rep,0)+(n-k)*area;a_k+=area
        assert a_k==256*k*(n-k)
    keys=sorted(keys);code={k:i for i,k in enumerate(keys)}
    allowed={}
    for k in range(1,n):
        for a in range(N): allowed[k,a]={b for b in range(N) if (k,a,b) in pair}
    if band is None: first=range(N)
    else:
        assert g[0]+8*band in g and g[-1]-8*band in g
        # Either endpoint and every root cell in it, without requiring a least label.
        first=[a for a in range(N) if g[a+1]<=g[0]+8*band or g[a]>=g[-1]-8*band]
    rootnum=0;canonical=set()
    def enum(pref,domains):
        nonlocal rootnum
        if len(pref)==n:
            rootnum+=1
            line=pref+[N-1-a for a in pref]
            group=[(line+line)[j:j+n] for j in range(2*n)]
            rev=list(reversed(line))
            group.extend((rev+rev)[j:j+n] for j in range(2*n))
            canonical.add(tuple(min(group)))
            return
        i=len(pref)
        for a in domains[0]:
            new=[pool&allowed[j-i,a] for j,pool in enumerate(domains[1:],i+1)]
            if all(new):enum(pref+[a],new)
    enum([],[set(first)]+[set(range(N)) for i in range(n-1)])
    edges=list(combinations(range(n),2))
    patterns=sorted({tuple(code[pair[j-i,labs[i],labs[j]]] for i,j in edges) for labs in canonical})
    return keys,weights,patterns,edges,rootnum

try:
    from flint import fmpz_mat
except ImportError:
    fmpz_mat=None

def spd(M):
    if fmpz_mat is not None:
        # Every eigenvalue is real, so det(tI+M) has only negative roots exactly
        # when every coefficient is positive. FLINT reconstructs them exactly.
        return all(v>0 for v in (-fmpz_mat(M)).charpoly().coeffs())
    M=[[Q(v) for v in row[::-1]] for row in M[::-1]]
    for k in range(len(M)):
        q=M[k][k]
        if q<=0:return False
        for i in range(k+1,len(M)):
            ratio=M[i][k]/q
            if ratio:
                for j in range(i,len(M)):
                    M[j][i]=M[i][j]=M[i][j]-ratio*M[k][j]
    return True

def verify(file):
    data=json.loads(file.read_text())
    n,g,p,T=data['n'],data['grid'],data['p'],data['T']
    assert T>0 and g==sorted(set(g)) and g==[-v for v in g[::-1]] and g[-1]==4*n
    assert all(type(v)==int and v>=0 for v in p)
    band=data.get('band')
    keys,weights,patterns,edges,num_boxes=get_geometry(n,g,band)
    assert len(keys)==len(p) and len(patterns)==len(data['d'])
    if 'parent' in data:
        old,oldkeys=verify(file.with_name(data['parent']))
        pg=old['grid']; oldlookup={k:i for i,k in enumerate(oldkeys)}
        assert n==2*old['n'] and set(2*x for x in pg)<=set(g)
        for i,(k,u,v) in enumerate(keys):
            if min(g[u],g[v])<g[0]+8*band or max(g[u+1],g[v+1])>g[-1]-8*band:continue
            if k%2:assert p[i]==0;continue
            a=bisect_right(pg,Q(g[u]+g[u+1],4))-1
            b=bisect_right(pg,Q(g[v]+g[v+1],4))-1
            assert 2*pg[a]<=g[u]<g[u+1]<=2*pg[a+1] and 2*pg[b]<=g[v]<g[v+1]<=2*pg[b+1]
            j=oldlookup[pair_class(n//2,k//2,a,b,len(pg)-1)]
            assert 2*p[i]*old['T']<=T*old['p'][j]
    assert T==100000031
    rank_goal=99999200
    rank_checks=0
    worst=0
    if 'local_t' in data:assert len(data['local_t'])==len(patterns)
    else:assert len(data['t'])==len(data['l'])==len(keys)
    for u,(pat,d) in enumerate(zip(patterns,data['d'])):
        assert len(d)==n and all(type(k)==int for k in d)
        M=[[0]*n for i in range(n)]
        for i in range(n):M[i][i]=d[i]
        if 'local_t' in data:
            tau=data['local_t'][u]; assert len(tau)==len(pat)
            ell=[(p[a]**2+4*t-1)//(4*t) for a,t in zip(pat,tau)]
        else:tau=[data['t'][i] for i in pat];ell=[data['l'][i] for i in pat]
        for (i,j),t,l,a in zip(edges,tau,ell,pat):
            assert type(t)==type(l)==int and t>=0 and l>=0 and p[a]**2<=4*l*t
            M[i][j]=M[j][i]=t
        assert spd(M),u
        ub=sum(d)+2*sum(tau)+4*sum(ell)
        assert ub<=4*T,u
        local_p=[p[a] for a in pat]
        basic=sum(d)+2*sum(tau)+sum((z*z+t-1)//t for z,t in zip(local_p,tau))
        if basic>4*rank_goal:
            rank_checks+=1
            assert check_profile(local_p,tau,d,edges,rank_goal),u
        worst=max(worst,ub)
    rho=Q(sum(weights[key]*p[i] for i,key in enumerate(keys)),128*n*n*T)
    rank_rho=rho*T/rank_goal
    print(file.name,'boxes',num_boxes,'patterns',len(patterns),'planarity checks',rank_checks,'original rho',rho,'rank-two rho',rank_rho,flush=True)
    if n==48:
        assert rank_rho==Q(287923669,479996160)
        print('Final bound: area >= (287923669/479996160) * pi^2',flush=True)
    return data,keys
if __name__=='__main__': verify(Path(sys.argv[1]))
