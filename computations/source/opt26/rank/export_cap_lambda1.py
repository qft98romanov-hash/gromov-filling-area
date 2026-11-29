"""Fix lambda=1, optimize c exactly for rounded top diagonal, verify by integers."""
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
a=np.load(sys.argv[1]);src=Path(str(a['source']));z,edges=get_boundary(src);n=z['n'];T=z['T'];Q=10**15
W=np.zeros((n,n));ii,jj=np.triu_indices(n,1);W[ii,jj]=np.array(edges,dtype=float)/T;W-=W.T
top=np.array(a['d'][:-1]);ev=np.linalg.eigvalsh(np.diag(top)+1j*W/2)[0]
pad=max(1000,int(np.ceil(-ev*Q))+1000);dtop=[int(np.ceil(q*Q))+pad for q in top];last=Q-sum(dtop)
assert last>0
d=dtop+[last];sigma=np.ones(n);sigma[0]=-1;K=W/2;dd=np.array(dtop)/Q
bvec=dd*sigma+K@((K@sigma)/dd);S=sigma@bvec;assert S>0
copt=2*np.sqrt((last/Q)/S)*bvec
eps=1e-8
while True:
 co=[int(round(q*Q*(1-eps))) for q in copt];it=iter(edges)
 weights=[-co[i]*T if j==n else next(it)*Q for i,j in combinations(range(n+1),2)]
 if exact_schur(n+1,list(range(len(weights))),weights,[v*T for v in d]):break
 eps*=10
 assert eps<.01
rho=Fraction(z['rho'])+Fraction(sum(co)-2*co[0],2*n*Q)
res=dict(source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),Q=Q,lambda_num=Q,c=co,d=d,rho=str(rho),area=float(rho)*np.pi**2,pad=pad,epsilon=eps)
Path(sys.argv[2]).write_text(json.dumps(res,indent=2))
print('EXACT lambda=1',rho,'times pi^2','area',res['area'],'pad',pad,'eps',eps,flush=True)
