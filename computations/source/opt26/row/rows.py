from pathlib import Path
import sys,json,bisect
import numpy as np
from itertools import combinations
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
src=Path(__file__).resolve().parents[1]/'rank'/'oriented'
sys.path.insert(0,str(src))
from geom import profiles
from weights import key
z=json.loads((src/'joint_fixed-L2.json').read_text()); n=z['n'];g=z['grid'];m=len(g)-1;T=z['T']; pairs=list(combinations(range(n),2));keys,_,patterns=profiles(n,g,z['band']); ids={k:i for i,k in enumerate(keys)}; pats={x:i for i,x in enumerate(patterns)}
def get(k):
 labs=[bisect.bisect_right(g,4*n-8*j+(-2 if j<=k else 2))-1 for j in range(n)]
 cyc=labs+[m-1-v for v in labs];pos=list(range(n))*2
 lab,ix=min((tuple((v+v)[r:r+n]),(p+p)[r:r+n]) for v,p in [(cyc,pos),(cyc[::-1],pos[::-1])] for r in range(2*n))
 def codes(l):return tuple(ids[key(n,j-i,l[i],l[j],m)] for i,j in pairs)
 di=np.empty(n);di[ix]=np.array(z['d'][pats[codes(lab)]])/T
 w=np.zeros((n,n));ix1,ix2=np.triu_indices(n,1);w[ix1,ix2]=np.array(z['p'])[list(codes(labs))]/T;w-=w.T.copy()
 h=np.diag(2*di[1:])+1j*w[1:,1:];A=cho_solve(cho_factor(h),np.eye(n-1)).real;b=w[0,1:];slack=2*di[0]-b@A@b
 return A,b,slack,di, w,labs
if __name__=='__main__':
 data=[get(k) for k in range(n)]; print('identity checks minmax',min(z[2] for z in data),max(z[2] for z in data),flush=True)
 # Reflection about anchor sends plus to minus with reversed indices; first run independent coordinates.
 j=np.arange(n-1); sets=np.array([np.where(j<k,j,j+n-1) for k in range(n)])
 A=np.array([d[0] for d in data]);b=np.array([d[1] for d in data]);f=np.einsum('kij,kj->ki',A,b);baseline=np.array([d[2] for d in data]);N=2*(n-1)
 def vals(x):
  y=x[sets];ay=np.einsum('kij,kj->ki',A,y);return baseline-np.sum(y*(ay+2*f),axis=1)
 def jac(x):
  y=x[sets];out=np.zeros((n,N));out[np.arange(n)[:,None],sets]=-2*(np.einsum('kij,kj->ki',A,y)+f);return out
 scale=np.full(n,1.0);v=minimize(lambda x:-sum(x),np.zeros(N),jac=lambda x:-np.ones(N),constraints=[{'type':'ineq','fun':lambda x:vals(x)/scale,'jac':lambda x:jac(x)/scale[:,None]}],method='SLSQP',options={'maxiter':1500,'ftol':2e-11,'disp':True});print(v.success,v.message,min(vals(v.x)),sum(v.x), 'gain',sum(v.x)*np.pi**2/(2*n),flush=True);np.save(Path(__file__).with_name('opt.npy'),v.x)
