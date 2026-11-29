"""Optimize one exact-support boundary cap by a single SDP."""
import sys,json,bisect,time
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy import sparse
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'deps'))
import clarabel
sys.path.insert(0,str(base/'oriented'))
from weights import geometric_weights,key
src=Path(sys.argv[1]);out=Path(sys.argv[2]);z=json.loads(src.read_text());n=z['n'];m=n+1
keys={k:i for i,k in enumerate(sorted(geometric_weights(n,z['grid'])[0]))}
labs=[bisect.bisect_right(z['grid'],4*n-abs(8*i-4))-1 for i in range(n)]
W=np.zeros((m,m))
for i in range(n):
 for j in range(i+1,n):W[i,j]=z['p'][keys[key(n,j-i,labs[i],labs[j],len(z['grid'])-1)]]/z['T']
W-=W.T
nv=1+n+m;rows=[];cols=[];vals=[];rhs=[1.,0.,1.]
rows +=[0,1];cols +=[0,0];vals +=[1.,-1.]
for i in range(m):rows.append(2);cols.append(1+n+i);vals.append(1.)
dim=2*m;offset=3
def emit(i,j,col,val):
 if i>j:i,j=j,i
 rows.append(offset+j*(j+1)//2+i);cols.append(col);vals.append(val*(np.sqrt(2) if i!=j else 1.))
for i in range(m):
 emit(i,i,1+n+i,-2.);emit(i+m,i+m,1+n+i,-2.)
for i in range(n):
 for j in range(i+1,n):
  emit(i,j+m,0,W[i,j]);emit(j,i+m,0,-W[i,j])
 # K_{i,n}=-c_i: real representation -K and K, then negate affine.
 emit(i,n+m,1+i,-1.);emit(n,i+m,1+i,1.)
rhs +=[0.]*(dim*(dim+1)//2)
A=sparse.csc_matrix((vals,(rows,cols)),shape=(len(rhs),nv));q=np.zeros(nv)
q[0]=-float(Fraction(z['rho']));sigma=np.ones(n);sigma[0]=-1;q[1:1+n]=-sigma/(2*n)
settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1;settings.max_iter=150
settings.tol_gap_rel=1e-10;settings.tol_gap_abs=1e-11;settings.tol_feas=1e-11
t=time.monotonic()
res=clarabel.DefaultSolver(sparse.csc_matrix((nv,nv)),q,A,np.array(rhs),[clarabel.NonnegativeConeT(3),clarabel.PSDTriangleConeT(dim)],settings).solve()
x=np.array(res.x);print('status',res.status,'lambda',x[0],'gain',sigma@x[1:1+n]/(2*n)*np.pi**2,'area',-res.obj_val*np.pi**2,'seconds',time.monotonic()-t,flush=True)
np.savez(out,lam=x[0],c=x[1:1+n],d=x[1+n:],source=str(src),W=W,objective=-res.obj_val)
