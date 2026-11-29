from column_upper import check
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import minimize
from fractions import Fraction
from verify_double import get_boundary
f,seed,out=sys.argv[1:4];S=int(sys.argv[4]) if len(sys.argv)>4 else 4
z,edges=get_boundary(f);n=z['n'];T=z['T'];W=np.zeros((n,n));W[np.triu_indices(n,1)]=np.array(edges)/T;W-=W.T.copy();sg=np.r_[-1.,np.ones(n-1)];ss=json.loads(Path(seed).read_text());t0=ss['t_num']/ss['unit'];off=np.array(ss['offset'])/ss['unit'];rng=np.random.default_rng(3287);best=np.inf;cap=1-2e-11
def val(arr):
 t=arr[-1];x=arr[:-1].reshape((S,n));y=np.sqrt(np.maximum(1e-22,1-x*x));u=x@W.T;G=(np.sign(u)*y)@W-abs(u)*x/y
 gain=(1-(abs(u)*y).sum()/S)/t;return gain,np.r_[-G.ravel()/(S*t),-gain/t]
B=np.c_[np.tile(np.eye(n),(1,S))/S,-sg]
def proj(u,t):
 a=np.zeros(n)-2;b=np.zeros(n)+2
 for k in range(50):
  c=(a+b)/2;v=np.clip(u+c,-cap,cap).mean(0);a=np.where(v<t*sg,c,a);b=np.where(v>t*sg,c,b)
 return np.clip(u+(a+b)/2,-cap,cap)
def exact(arr):
 t=arr[-1];x=arr[:-1].reshape((S,n));Q=10**10;D=10**12;coef=round(D/(S*t));tests=[[coef,np.rint(xx*Q).astype('int64').tolist()] for xx in x];pt=Path(out+'.tmp');pt.write_text(json.dumps({'scale':Q,'weightscale':D,'tests':tests},separators=(',',':')));gain,up=check(f,pt);return up,pt
for it in range(16):
 scale=[.002,.04,.2,.5][it%4];vals=np.array([sg*t0+off*(-1)**i for i in range(S)]);vals=proj(vals+rng.normal(0,scale,vals.shape),t0)
 if it>0 and it%4 in [0,1]:vals=proj(saved[:-1].reshape((S,n))+rng.normal(0,scale,vals.shape),saved[-1]);t=saved[-1]
 else:t=t0
 sol=minimize(val,np.r_[vals.ravel(),t],jac=True,bounds=[(-cap,cap)]*(S*n)+[(.02,.22)],constraints=[{'type':'eq','fun':lambda x:B@x,'jac':lambda x:B}],method='SLSQP',options={'ftol':2e-10,'maxiter':400})
 up,pt=exact(sol.x);print('trial',it,sol.nit,sol.success,float(up)*np.pi**2,flush=True)
 if best>float(up):best=float(up);saved=sol.x;pt.replace(out)
