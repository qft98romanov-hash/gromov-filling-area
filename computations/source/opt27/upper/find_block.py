"""Search a dual certificate for a block of consecutive dyadic refinements."""
import numpy as np,json,sys
from scipy.stats import qmc
from scipy.optimize import linprog
from pathlib import Path
from fractions import Fraction as Q
p=Path(__file__).resolve().parent;K=int(sys.argv[1]);q=10**6;Y=10**11;rng=np.random.default_rng(45);pair=[(i,k) for k in range(K) for i in range(k+1)]
M=16;U=qmc.Sobol(K,scramble=True,seed=8077).random_base2(M);tt=2*np.pi*U;tt[:,-1]=np.where(U[:,-1]>.5,np.pi/2,-np.pi/2);P=np.trunc(q*np.stack([np.cos(tt),np.sin(tt)],axis=2)).astype(np.int64);assert np.sum(P*P,axis=2).max()<=q*q
a=np.c_[np.full(len(tt),q),P[:,:,0]];b=P[:,:,1];Z=np.array([a[:,i]*b[:,k] for i,k in pair]);w=np.array([2.**(-k) for i,k in pair]);out=linprog(-w,A_ub=Z.T/(q*q),b_ub=np.ones(len(tt)),bounds=[(None,None)]*len(w),method='highs',options={'threads':1});assert out.success
y=np.round(-out.ineqlin.marginals*Y).astype('int64');pos=np.flatnonzero(y>0);r=Q(sum(int(y[j]) for j in pos),Y)
for j,(i,k) in enumerate(pair):r+=abs(Q(1,2**k)-Q(sum(int(Z[j,h])*int(y[h]) for h in pos),Y*q*q))
total=r/(1-Q(1,2**K));z=dict(K=K,q=q,Y=Y,rows=[[int(y[i]),P[i].tolist()] for i in pos],block=str(r),all=str(total));(p/f'dyadic_block{K}.json').write_text(json.dumps(z,separators=(',',':')));print(K,len(pos),r,float(r),total,float(total),flush=True)
