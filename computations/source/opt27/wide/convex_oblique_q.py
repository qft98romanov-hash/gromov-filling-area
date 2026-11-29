from pathlib import Path
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from fractions import Fraction
from sympy import Matrix
import json,sys
from fractions import Fraction
threshold=Fraction(sys.argv[1])
P=Path(__file__).resolve().parent;B=P.parent/'bulk';seed=np.load(P/'oblique-seed.npz');f=np.load(B/'real0.npz');n=14;g=f['grid']/8;labs=np.fromfile(B/'real0.bin','u1').reshape(-1,n);Y=np.r_[np.eye(n),-np.eye(n)];G=Y[1:n+1]-Y[:n];q=float(threshold);vec=np.ones(n)*q;eye=np.eye(n);I=eye;O=np.zeros((n,n));e=.000125;C=np.vstack([np.c_[G,O,O],np.c_[G,O,-(1-q+e)*I],np.c_[-G,-(1-q+e)*I,O],np.c_[G,(1+q+e)*I,O],np.c_[-G,O,(1+q+e)*I],np.c_[O,I,I]]);lower=np.r_[np.full(n,-1+e),np.full(5*n,-np.inf)];upper=np.r_[np.full(n,1-e),np.full(2*n,q-e),np.ones(3*n)];constraint=LinearConstraint(C,lower,upper);vbits=np.r_[np.zeros(n),np.ones(2*n)];rng=np.random.default_rng(774)
a=labs[13411];b=Bounds(np.r_[g[a]+e,np.zeros(2*n)],np.r_[g[a+1]-e,np.ones(2*n)]);columns=[];points=[];R=80000
def new(co):
 res=milp(np.r_[np.zeros(n),co,co],integrality=vbits,bounds=b,constraints=constraint)
 assert res.success
 pt=np.rint(res.x[:n]*R).astype(int);vv=G@pt/R;assert np.max(abs(vv))<1 and np.all(pt/R>g[a]) and np.all(pt/R<g[a+1]);cat=(abs(vv)<q).astype(int);assert (abs(abs(vv)-q)>.00001).all();return pt,cat
for it in range(160):
 if it<12:d=rng.standard_normal(n)
 else:
  A=np.array(columns);z=linprog(np.r_[np.zeros(len(A)),np.ones(2*n)],A_eq=np.r_[np.c_[A.T,eye,-eye],np.ones((1,len(A)+2*n))],b_eq=np.r_[vec,1],bounds=(0,None),method='highs') if False else linprog(np.r_[np.zeros(len(A)),np.ones(2*n)],A_eq=np.r_[np.c_[A.T,eye,-eye],np.r_[np.ones(len(A)),np.zeros(2*n)][None,:]],b_eq=np.r_[vec,1],bounds=(0,None),method='highs')
  if z.fun<1e-9:
   ind=np.flatnonzero(z.x[:len(A)]>1e-9);A=A[ind];S=Matrix(np.r_[A.T,np.ones((1,len(A)),int)].tolist());bq=Matrix([threshold.numerator]*n+[threshold.denominator])/threshold.denominator;ww=S.gauss_jordan_solve(bq)[0];assert all(t>0 for t in ww)
   doc=dict(n=n,row=13411,grid_ticks=f['grid'].tolist(),labels=a.tolist(),xscale=R,q=str(threshold),profiles=[points[i].tolist() for i in ind],probabilities=[str(z) for z in ww]);(P/f'oblique-neutral-{threshold.numerator}_{threshold.denominator}.json').write_text(json.dumps(doc,indent=2)+'\n');print('exact neutral distribution',len(ind),'of',len(A),list(ww),flush=True);break
  d=z.eqlin.marginals[:n]
 pt,cat=new(d)
 if cat.tolist() in [a.tolist() for a in columns] and it>11:
  print('separated',z.fun,'direction',d,'column score',d@(cat-vec));break
 columns.append(cat);points.append(pt)
else:print('no',len(columns))
