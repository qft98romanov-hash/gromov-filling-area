"""Standard-library-only exact verification of the ancestor-coupled quarter caps."""
import sys,json,hashlib
from pathlib import Path
from fractions import Fraction
from itertools import combinations
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cap'))
import verify_branch as vb
rec=json.loads(Path(sys.argv[1]).read_text())
src=Path(rec['base']);oldfile=Path(rec['parent'])
assert hashlib.sha256(src.read_bytes()).hexdigest()==rec['base_sha256']
assert hashlib.sha256(oldfile.read_bytes()).hexdigest()==rec['parent_sha256']
data=json.loads(oldfile.read_text());old,weights=vb.get_boundary(src)
n=old['n'];m=n+1;T=old['T'];Q=data['Q'];Qnew=rec['Q'];v=rec['child_column']
assert Qnew==1000*Q and len(v)==m and all(type(x)==int for x in v) and v[-1]>0
splits={tuple(s['path']):s['pair'] for s in data['splits']}
assert len(rec['new_diagonals'])==len(data['leaves'])
for leaf,slack in zip(data['leaves'],rec['new_diagonals'],strict=True):
 budget=1000*sum(leaf['d'])
 re=[[0]*(m+1) for _ in range(m+1)];im=[[0]*(m+1) for _ in range(m+1)]
 for i,d in enumerate(leaf['d']):re[i][i]=2*T*d*1000
 re[m][m]=2*T*slack
 for w,(i,j) in zip(weights,combinations(range(n),2),strict=True):im[i][j]=Qnew*w
 for i,c in enumerate(data['c']):im[i][n]=-1000*T*c
 for i,c in enumerate(v):im[i][m]=-T*c
 for lev,(ang,tau) in enumerate(zip(leaf['path'],leaf['t'],strict=True)):
  i,j=splits[tuple(leaf['path'][:lev])];assert j<n
  a,b=vb.DIRECTIONS[ang]
  re[i][j]-=1000*tau*T*a;im[i][j]-=1000*tau*T*b
  budget-=tau*(1306 if a and b else 923)
 assert slack==1000*Q-budget and slack>0
 # The new leaf budget is exactly one: all previous diagonal/multiplier
 # values are unchanged, and its previous slack is the new diagonal.
 vb.positive(re,im)
 # Replacing v by -v is congruence by diag(1,...,1,-1), so the right
 # child needs no additional numerical or symbolic assumption.
cnt,extra,rho0=vb.verify(src,oldfile)
gain=Fraction(v[-1],4*n*Qnew);rho=rho0+gain
assert str(rho0)==rec['old_rho'] and str(gain)==rec['gain'] and str(rho)==rec['rho']
print('Verified',cnt,'enlarged conditional matrices and both children by congruence.')
print('Added coefficient:',gain)
print('Total area coefficient:',rho,'times pi^2')
