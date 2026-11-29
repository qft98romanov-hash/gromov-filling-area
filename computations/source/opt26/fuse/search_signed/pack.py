import numpy as np,json,sys
from geom import profiles
from verify import witness,verify
from fractions import Fraction
from pathlib import Path
n,grid,w,d=(lambda s:(int(s['n']),s['grid'].tolist(),s['w'],s['d']))(np.load(sys.argv[1]))
keys,weight,patterns=profiles(n,grid)
Q=10**8
p=np.rint(Q*w).astype(np.int64).tolist()
diags=[]
for pattern,row in zip(patterns,d):
    initial=np.rint(Q*row).astype(np.int64).tolist()
    pad=1
    while not witness(n,pattern,p,[x+pad for x in initial]):
        pad*=2
    diags.append([x+pad for x in initial])
T=max(map(sum,diags))
rho=Fraction(sum(m*q for m,q in zip(weight,p)),128*n*n*T)
path=Path(sys.argv[1]).with_suffix('.json')
path.write_text(json.dumps(dict(n=n,grid=grid,T=T,p=p,d=diags,rho=str(rho)),separators=(',',':')))
verify(path)
print("area",float(rho)*np.pi**2)
