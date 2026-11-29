"""Sharper normalization of an already verified unsigned certificate by scalar minimization."""
from fractions import Fraction
from math import isqrt
import json,sys
from pathlib import Path
from geom import profiles

def evaluate(path):
    data=json.loads(path.read_text())
    n,grid=data['n'],data['grid']
    _, weights, patterns=profiles(n,grid,data.get('band'))
    bound=Fraction(0)
    if 'parent' in data:
        bound,_ = evaluate(path.with_name(data['parent']))
    largest=0
    for i,pattern in enumerate(patterns):
        tau=data['local_t'][i] if 'local_t' in data else [data['t'][e] for e in pattern]
        K=2*sum(tau)+sum(data['d'][i])
        S=0
        for e,t in zip(pattern,tau):
            p=data['p'][e]
            if t:
                S+=(p*p+t-1)//t
            else:
                assert p==0
        assert K>=0
        val=isqrt(K*S)
        largest=max(largest,val+(val*val<K*S))
    budget=Fraction(largest,2*data['T'])
    bound=max(bound,budget)
    rho=Fraction(sum(m*p for m,p in zip(weights,data['p'])),128*n*n*data['T'])
    print(n,'local',budget,'cumulative',bound,'normalized rho',rho/bound,flush=True)
    return bound,rho/bound

if __name__=='__main__':evaluate(Path(sys.argv[1]))
