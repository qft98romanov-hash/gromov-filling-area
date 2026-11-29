"""Rationalize and independently check a floating cap proposal."""
import sys,json,hashlib
from pathlib import Path
from fractions import Fraction
from itertools import combinations
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'caps'))
from verify_cap import get_boundary
sys.path.insert(0,str(base/'oriented'))
from verify import exact_schur
inp=Path(sys.argv[1]);out=Path(sys.argv[2]);a=np.load(inp)
src=Path(str(a['source']));z,edges=get_boundary(src);n=z['n'];T=z['T'];Q=10**12
lam=int(round(float(a['lam'])*Q));cc=[int(round(x*Q)) for x in a['c']];dd=[int(round(x*Q)) for x in a['d']]
weights=[];it=iter(edges)
for i,j in combinations(range(n+1),2):weights.append(-cc[i]*T if j==n else next(it)*lam)
pad=1
while True:
 d=[x+pad for x in dd]
 if min(d)>0 and exact_schur(n+1,list(range(len(weights))),weights,[x*T for x in d]):break
 pad*=2
den=max(sum(d),lam)
assert lam>=0
rho=Fraction(z['rho'])*Fraction(lam,den)+Fraction(sum(cc)-2*cc[0],2*n*den)
res=dict(source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),Q=den,lambda_num=lam,c=cc,d=d,rho=str(rho),area=float(rho)*np.pi**2,pad=pad)
out.write_text(json.dumps(res,indent=2))
print('EXACT',str(rho),'times pi^2','area',res['area'],'lambda',lam/den,'pad',pad,flush=True)
