import numpy as np
from itertools import combinations,permutations
from scipy.optimize import milp,Bounds, LinearConstraint
from scipy.sparse import csr_matrix
n=56
def boxes():
 for labels,dels in [(0,[1]),(1,[1,1,1]),(1,[1,2])]:
  choices=permutations(range(n),2) if len(dels)==2 else combinations(range(n), len(dels))
  for pos in choices:
   d=np.ones(n,dtype=np.int8);d[list(pos)]-=dels
   X=np.r_[labels,labels+np.cumsum(d)][:-1]
   if min(X)>=0 and max(X)<=55:yield X 
def canonical(k,u,v):
 t=lambda k,i,j: min((k,i,j),(k,j,i),(k,55-i,55-j),(k,55-j,55-i))
 return min(t(k,u,v),t(56-k,v,55-u))
pairs={}
for k in range(1,56):
 for u in [0,1,54,55]:
  for v in range(56):
   x=u-27.5;y=v-27.5
   if abs(x-y)<=k and abs(x+y)<=56-k:
    w=canonical(k,u,v);pairs.setdefault(w,len(pairs))
print('paircells',len(pairs),flush=True)
taken=set(); rows=[]; cols=[];data=[]; representatives=[]
for X in boxes():
 XX=np.r_[X,55-X]
 # Already accounts for choosing either endpoint, sign reversals, order? positive anchored included
 keys=set()
 for i in np.where(np.isin(X,[0,1,54,55]))[0]:
  for k in range(1,56):
   w=canonical(k,int(XX[i]),int(XX[i+k]));keys.add(pairs[w])
 key=tuple(sorted(keys))
 if key in taken:continue
 col=len(taken);taken.add(key); representatives.append(X.copy())
 rows+=list(key);cols +=[col]*len(key);data +=[1]*len(key)
A=csr_matrix((np.array(data,dtype=float),(rows,cols)),shape=(len(pairs),len(taken)))
print('distinct covering sets',A.shape,'min max sizes',A.sum(axis=0).min(),A.sum(axis=0).max(),flush=True)
N=A.shape[1]
# LP optimal dual establishes fractional lower bound
from scipy.optimize import linprog
out=linprog(np.ones(N),A_ub=-A,b_ub=-np.ones(len(pairs)),bounds=(0,1),method='highs')
print('fractional',out.success,out.fun,flush=True)
out=milp(np.ones(N),integrality=np.ones(N),bounds=Bounds(0,1),constraints=LinearConstraint(A,lb=1,ub=np.inf),options={'time_limit':75})
print('integer',out.message,out.fun,flush=True)
inds=np.where(out.x>0.5)[0]
assert np.min(A[:,inds].sum(axis=1))>=1
for idx in inds:
 x=representatives[idx]; dif=np.diff(np.r_[x,55-x[0]])
 print('indices of increments !=1',x[0],[(int(i),int(dif[i])) for i in np.where(dif!=1)[0]])

