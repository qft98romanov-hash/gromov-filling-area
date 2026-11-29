"""Optional independent characteristic-polynomial check of the local end-cap matrix."""
from itertools import combinations
from pathlib import Path
import json,sys
from flint import fmpz_mat
from verify_cap import get_boundary,Q

def check(path,cap):
    data,coefficients=get_boundary(path)
    entry=json.loads(Path(cap).read_text())
    n=data['n']; m=n+1; T=data['T']
    coefficient=iter(coefficients)
    H=fmpz_mat(2*m,2*m)
    for i,value in enumerate(entry['d']):
        H[i,i]=H[i+m,i+m]=-2*value*T
    for i,j in combinations(range(m),2):
        weight=(-entry['c'][i]*T if j==n else next(coefficient)*entry.get('lambda',Q))
        H[i,j+m]=H[j+m,i]=weight
        H[j,i+m]=H[i+m,j]=-weight
    assert all(value>0 for value in H.charpoly())
    print('Positive definite; real dimension',2*m)
if __name__=='__main__':check(*sys.argv[1:])
