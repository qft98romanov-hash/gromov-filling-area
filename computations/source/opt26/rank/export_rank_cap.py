import sys,json,inspect
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'oriented'))
import geom
c=json.loads((base/'oriented/joint_fixed-L2.json').read_text());n=c['n'];T=c['T']
a=np.load(base/'rank_scan56.npz');index=int(np.argmax(a['lb']));z=a['z'][index]
Q=10**9;vector=np.rint(np.c_[z.real,z.imag]*(Q-2)).astype('int64').tolist()
assert all(x*x+y*y<=Q*Q for x,y in vector)
pat=a['pats'][index].tolist();ii,jj=np.triu_indices(n,1)
num=sum(c['p'][k]*(vector[i][0]*vector[j][1]-vector[i][1]*vector[j][0]) for k,i,j in zip(pat,ii,jj))
lower=Fraction(abs(num),T*Q*Q)
rho=Fraction(c['rho']);cap=rho/lower
source=inspect.getsource(geom._profiles.__wrapped__)
source=source.replace('def _profiles(n, fixed_grid, band):','def recover(n, fixed_grid, band):')
source=source.replace('patterns=set()','patterns=set(); witnesses={}')
source=source.replace('patterns.add(tuple(ids[j-i][labels[i]][labels[j]] for i,j in pairs))','pattern=tuple(ids[j-i][labels[i]][labels[j]] for i,j in pairs)\n            patterns.add(pattern); witnesses[pattern]=tuple(labels)')
source=source.replace('return keys,[weights[k] for k in keys],sorted(patterns)','return witnesses')
source=source.replace('@lru_cache(maxsize=4)\n','')
ns=geom.__dict__.copy();exec(source,ns)
labels=ns['recover'](n,tuple(c['grid']),c.get('band'))[tuple(pat)]
# Feasible open box point. Grid coordinates are eight times X.
A=[];b=[]
for i in range(n):
 row=np.zeros(n+1);row[i]=1
 if i+1<n:row[i+1]=-1
 else:row[0]=1
 A.extend([row.copy(),-row.copy()]);b.extend([8,8])
for i,lab in enumerate(labels):
 row=np.zeros(n+1);row[i]=1;row[-1]=1;A.append(row);b.append(c['grid'][lab+1])
 row=np.zeros(n+1);row[i]=-1;row[-1]=1;A.append(row);b.append(-c['grid'][lab])
obj=np.zeros(n+1);obj[-1]=-1
lp=linprog(obj,A_ub=A,b_ub=b,bounds=[(None,None)]*n+[(0,None)],method='highs')
assert lp.success
out=dict(source='oriented/joint_fixed-L2.json',n=n,pattern_index=index,pattern=pat,Q=Q,vector=vector,labels=list(labels),profile_feasibility_slack=float(lp.x[-1]),profile_grid_units=lp.x[:-1].tolist(),norm_lower=str(lower),area_over_pi2_ceiling=str(cap),area_ceiling=float(cap)*np.pi**2)
(base/'fixed_rank2_cap.json').write_text(json.dumps(out,indent=2))
print({k:v for k,v in out.items() if k not in ['pattern','vector','labels','profile_grid_units']})
