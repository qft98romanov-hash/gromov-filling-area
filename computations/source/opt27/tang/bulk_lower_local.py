"""Exact torus test at explicit interior profile, restricting bulk rescaling."""
import numpy as np,json,sys,math,bisect
from pathlib import Path
from itertools import combinations
from fractions import Fraction
from scipy.optimize import minimize
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'opt26'/'cap'/'oriented'))
from weights import geometric_weights,key
src,out=sys.argv[1:3];z=json.loads(Path(src).read_text());n=z['n'];T=z['T'];g=np.array(z['grid']);keys={k:i for i,k in enumerate(sorted(geometric_weights(n,g.tolist())[0]))};P=np.array(z['p'])/T;M=len(g)-1;sg=np.array([-1]+[1]*(n-1));ia,ib=np.triu_indices(n,1);AA=4*n;yy=np.arange(n)*np.pi/n;ct=np.array([[[keys.get(key(n,k,u,v,M),-1) for v in range(M)] for u in range(M)] for k in range(n)])
def getW(x):
 labs=np.searchsorted(g,x,side='right')-1;edge=ct[ib-ia,labs[ia],labs[ib]];assert min(edge)>=0;w=np.zeros((n,n));w[ia,ib]=P[edge];return w-w.T,edge
def local(w,theta):
 def fun(th):
  a=np.cos(th);b=np.sin(th);wa=w@a;wb=w@b;return -a@wb,b*wb+a*wa
 sol=minimize(fun,theta,jac=True,method='L-BFGS-B',options={'ftol':1e-14,'maxiter':160});return sol.x,-sol.fun
rng=np.random.default_rng(6423);best=.8;unit=10**9;pp=np.asarray(z['p'],dtype=object)
def test(x,theta):
 global best
 nums=np.rint(x*10**6).astype('int64');dd=np.diff(np.r_[nums,-nums[0]])
 if abs(dd).max()>=8e6 or any(i%1000000==0 and i//1000000 in g for i in nums) or max(abs(nums))>=(4*n-8)*10**6:return
 w,edges=getW(nums/10**6);th,a=local(w,theta)
 if a<best+.00000001:return
 xs=np.rint(np.cos(th)*(unit-1)).astype('int64');ys=np.rint(np.sin(th)*(unit-1)).astype('int64');assert np.max(xs*xs+ys*ys)<=unit*unit;val=abs(sum(t*(int(xs[i])*int(ys[j])-int(xs[j])*int(ys[i])) for t,(i,j) in zip(pp[edges],zip(ia,ib))))/Fraction(T*unit*unit)
 if val>best:
  best=float(val);data={'n':n,'profile_num':nums.tolist(),'profile_den':10**6,'unit':unit,'xs':xs.tolist(),'ys':ys.tolist(),'action':str(val)};Path(out).write_text(json.dumps(data,separators=(',',':')));print(best,max(abs(nums))/1e6,flush=True)
for a in np.linspace(.01,.993,80):
 for k in [1,3,7,12,17,23,27,35]:
  th=k*np.pi/n/36;v=np.arcsin(a*np.cos(yy+th))*8*n/np.pi+.00001*np.cos(yy);test(v,yy)
for i in range(15000):
 a=rng.uniform(.2,.95);th=rng.uniform(0,np.pi);f=np.arcsin(a*np.cos(yy+th))*8*n/np.pi; noise=np.sum(rng.normal(0,9,3)[:,None]*np.cos(np.array([1,3,5])[:,None]*yy+rng.uniform(0,6,3)[:,None]),axis=0)
 x=f+noise;v=max(abs(np.diff(np.r_[x,-x[0]])));x*=min(1,7.999/v);test(x,yy+rng.normal(0,.03,n))
