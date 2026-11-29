import sys,json,hashlib
from pathlib import Path
from itertools import combinations
from fractions import Fraction
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'caps'))
from verify_cap import get_boundary
sys.path.insert(0,str(base/'oriented'))
from verify import exact_schur
c=json.loads(Path(sys.argv[1]).read_text());src=Path(c['source'])
assert hashlib.sha256(src.read_bytes()).hexdigest()==c['sha256']
z,edges=get_boundary(src);n=z['n'];T=z['T'];Q=c['Q'];lam=c['lambda_num'];co=c['c'];d=c['d']
assert 0<=lam<=Q and len(co)==n and len(d)==n+1 and sum(d)<=Q and all(x>0 for x in d)
it=iter(edges);weights=[-co[i]*T if j==n else next(it)*lam for i,j in combinations(range(n+1),2)]
assert exact_schur(n+1,list(range(len(weights))),weights,[x*T for x in d])
rho=Fraction(z['rho'])*Fraction(lam,Q)+Fraction(sum(co)-2*co[0],2*n*Q)
assert rho==Fraction(c['rho'])
print('VERIFIED',rho,'times pi^2')
