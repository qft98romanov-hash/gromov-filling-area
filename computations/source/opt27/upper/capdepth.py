import numpy as np
from scipy.optimize import linprog
from itertools import product
rng=np.random.default_rng(442)
for K in (2,3,4,5,6):
 if K<=4:
  n=[0,0,160,46,14][K];gr=np.linspace(0,2*np.pi,n,endpoint=False)
  axes=[gr]*(K-1)+[[np.pi/2,-np.pi/2]];tt=np.array(list(product(*axes)))
 else:tt=np.c_[rng.uniform(0,2*np.pi,(45000,K-1)),rng.choice([-np.pi/2,np.pi/2],45000)]
 a=np.c_[np.ones(len(tt)),np.cos(tt)];b=np.sin(tt);ij=[(i,k) for k in range(K) for i in range(k+1)];Z=np.array([a[:,i]*b[:,k] for i,k in ij]);d=np.array([2.**(-k) for _,k in ij]);sol=linprog(np.ones(len(tt)),A_eq=Z,b_eq=d,bounds=(0,None),method='highs');print(K,sol.fun,'tailtotal',sol.fun+2**(1-K),flush=True)
