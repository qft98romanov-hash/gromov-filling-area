"""Extension of the independent checker to an angular partition refined on an outer band."""
from pathlib import Path
import json,sys
from fractions import Fraction
from bisect import bisect_right
from itertools import combinations
try: import verify as core
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'opt26'/'fuse'/'oriented'));import verify as core
from geom import profiles
from weights import geometric_weights,key

def mappings(n,g,cg,b):
    fk=sorted(geometric_weights(n,g)[0]); ck=sorted(geometric_weights(n,cg)[0]); sub=[bisect_right([2*x for x in cg],lo+hi)-1 for lo,hi in zip(g,g[1:])];N=len(cg)-1
    limit=4*n-8*b
    def outer(u,v,grid):return min(grid[u],grid[v]) < -limit or max(grid[u+1],grid[v+1])>limit
    fine=[(1,k,u,v) if outer(u,v,g) else (0,*key(n,k,sub[u],sub[v],N)) for k,u,v in fk]; allgroups=sorted(set(fine));ids={v:i for i,v in enumerate(allgroups)}
    return [ids[v] for v in fine],[(-1 if outer(u,v,cg) else ids[(0,k,u,v)]) for k,u,v in ck],allgroups

ordinary=core.verify

def dispatch(path):
    obj=json.loads(Path(path).read_text());
    if 'central_grid' not in obj:return ordinary(path)
    n,g,cg,b=obj['n'],obj['grid'],obj['central_grid'],obj['refine_band'];assert set(cg)<=set(g) and 4*n-8*b in cg
    ms,cs,groups=mappings(n,g,cg,b);p,d,T=obj['p'],obj['d'],obj['T'];assert type(T) is int and T>0 and len(p)==len(ms) and all(type(a) is int for a in p)
    grouped=[None]*len(groups)
    for a,v in zip(ms,p):
        assert grouped[a] is None or grouped[a]==v
        grouped[a]=v
    _,w,pats=profiles(n,g,b);_,_,old=profiles(n,cg)
    signatures=set(tuple(ms[j] for j in row) for row in pats)
    for row in old:
        if all(cs[j]>=0 for j in row):signatures.add(tuple(cs[j] for j in row))
    assert len(signatures)==len(d)
    for row,dg in zip(sorted(signatures),d):
        assert len(dg)==n and all(type(v) is int and v>0 for v in dg) and sum(dg)<=T
        assert core.witness(n,row,grouped,dg)
    rho=Fraction(sum(a*v for a,v in zip(w,p)),128*n*n*T);assert Fraction(obj['rho'])==rho
    print(n,len(signatures),rho,'times pi²; selective grid validated',flush=True)
    return rho
if __name__=='__main__':
    core.verify=dispatch;dispatch(sys.argv[1])
