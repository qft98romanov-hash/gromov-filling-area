"""Triangular reallocation Ω+(1/r)d[−(H/2) i_Y Ω], with optimized taper scale and endpoint columns."""
import json,sys
from pathlib import Path
from itertools import combinations
from fractions import Fraction
import numpy as np
from scipy.linalg import cho_solve,cho_factor
from scipy.optimize import minimize
from verify_double import get_boundary,DIRECTIONS,positive
basefile=Path(sys.argv[1]);capfile=Path(sys.argv[2]);out=Path(sys.argv[3]);base,ed=get_boundary(basefile);src=json.loads(capfile.read_text());n=base['n'];Q=src['Q'];T=base['T'];p=np.asarray(src['c'])/Q;sig=np.ones(n);sig[0]=-1
w=np.zeros((n,n));w[np.triu_indices(n,1)]=np.asarray(ed)/T;w-=w.T.copy();splits={tuple(z['path']):z['pair'] for z in src['splits']}
V=[]
for k in range(n+1):
 u=np.ones(n);u[:k]=-1;u=np.r_[-u[-1],u[:-1]];V.append(w@u/2)
V=np.array(V);R=[];d=[]
for l in src['leaves']:
 H=np.diag(np.asarray(l['d'][:-1])/Q).astype(complex)+.5j*w;cost=1000*sum(l['d'][:-1]);path=tuple(l['path'])
 for k,(ang,t) in enumerate(zip(path,l['t'])):
  i,j=splits[path[:k]]; assert j<n; dx,dy=DIRECTIONS[ang];H[i,j]-=t*(dx+1j*dy)/(2*Q);H[j,i]=H[i,j].conj();cost-=t*(1306 if dx and dy else 923)
 R.append(cho_solve(cho_factor(H),np.eye(n)).real);d.append(1-cost/(1000*Q))
R=np.array(R);d=np.array(d);L=len(d);K=len(V);Rv=np.einsum('lij,kj->lki',R,V);vrv=np.einsum('lki,ki->lk',Rv,V)
# normalize variables by p or inverse marginal curvature; chol illconditioning makes direct SLSQP fragile; balance columns.
scale=np.minimum(1,np.sqrt(np.median(4*d[:,None]/np.diagonal(R,axis1=1,axis2=2),axis=0)));scale=np.r_[scale,scale,.003]
x0=np.r_[p*.99995,p*.99995,0.0]/scale
obj=np.r_[2*sig/3,sig/3,0]*scale
const=np.broadcast_to(4*d[:,None],(L,K))
def rows(x,jac=False):
 x=x*scale;a=x[-1];c0=x[:n];c1=x[n:2*n];rc0=R@c0;rc1=R@c1;f0=np.einsum('li,i->l',rc0,c0);f1=np.einsum('li,i->l',rc1,c1)
 rvc=Rv@c0
 if not jac:return np.r_[((const-f0[:,None]-2*a*rvc-a*a*vrv)/const).ravel(),(4*(1-a)*(d+a*(1-d))-f1)/(4*d)]
 mat=np.zeros((L*K+L,2*n+1));mat[:L*K,:n]=(-2*(rc0[:,None,:]+a*Rv)/const[:,:,None]).reshape((-1,n));mat[:L*K,-1]=(-2*(rvc+a*vrv)/const).ravel();mat[L*K:,n:2*n]=-2*rc1/(4*d[:,None]);mat[L*K:,-1]=(1-2*d-2*a*(1-d))/d
 return mat*scale
bnds=[(None,None)]*(2*n)+[(0,.2/scale[-1])]
s=minimize(lambda x:-x@obj,x0,jac=lambda x:-obj,bounds=bnds,constraints=[{'type':'ineq','fun':rows,'jac':lambda x:rows(x,True)}],method='SLSQP',options={'ftol':1e-9,'maxiter':170,'disp':True})
c0,c1,aa=np.split(s.x*scale,[n,2*n]);a=aa[0];rho=Fraction(base['rho']);print('NUM',s.success,s.fun,'initial',p@sig,'amin',min(rows(s.x)),'a',a,'area',(float(rho)+s.x@obj/(2*n))*np.pi**2,flush=True);np.savez(out,c0=c0,c1=c1,a=a)
