"""Apply the rank-two refinement after checking the integer PSD witnesses."""
from pathlib import Path
from itertools import combinations
from fractions import Fraction
import json
from geom import profiles
from planarity import check_profile

def evaluate(path):
    data=json.loads(path.read_text())
    n,grid,T=data['n'],data['grid'],data['T']
    goal=99999200
    assert T==100000031
    if 'parent' in data:
        evaluate(path.with_name(data['parent']))
    _,w,templates=profiles(n,grid,data.get('band'))
    edges=list(combinations(range(n),2))
    for seq,ts,d in zip(templates,data['local_t'],data['d'],strict=True):
        assert all(t>0 for t in ts)
        assert check_profile([data['p'][i] for i in seq],ts,d,edges,goal)
    rho=Fraction(sum(v*p for v,p in zip(w,data['p'])),128*n*n*goal)
    print(n,len(templates),'rank-two normalized coefficient',rho,flush=True)
    return rho
