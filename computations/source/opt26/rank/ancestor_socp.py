"""Genuine ancestor coupling: opposite child columns cancel old boundary traces."""
import sys,json,hashlib
from pathlib import Path
from itertools import combinations
from fractions import Fraction
import numpy as np
from scipy import sparse
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'deps'));import clarabel
sys.path.insert(0,str(base.parent/'cap'));import verify_branch as vb
src=Path(sys.argv[1]);oldfile=Path(sys.argv[2]);outfile=Path(sys.argv[3])
data=json.loads(oldfile.read_text());old,weights=vb.get_boundary(src)
n=old['n'];m=n+1;T=old['T'];Q=data['Q'];splits={tuple(s['path']):s['pair'] for s in data['splits']}
arrays=[];slacks=[];factors=[]
for leaf in data['leaves']:
 re=np.zeros((m,m));im=np.zeros((m,m))
 re[np.arange(m),np.arange(m)]=np.array(leaf['d'])/Q
 for w,(i,j) in zip(weights,combinations(range(n),2)):im[i,j]=w/(2*T)
 im[:n,n]=-np.array(data['c'])/(2*Q)
 budget=1000*sum(leaf['d'])
 for lev,(ang,tau) in enumerate(zip(leaf['path'],leaf['t'])):
  i,j=splits[tuple(leaf['path'][:lev])];a,b=vb.DIRECTIONS[ang]
  re[i,j]-=tau*a/(2*Q);im[i,j]-=tau*b/(2*Q)
  budget-=tau*(1306 if a and b else 923)
 H=re+1j*im;H=np.triu(H)+np.triu(H,1).conj().T
 slack=1000*Q-budget;assert slack>0
 B=np.linalg.inv(H).real;B=(B+B.T)/2
 ev,vec=np.linalg.eigh(B);assert ev.min()>0
 L=np.sqrt(ev)[:,None]*vec.T
 factors.append(L/(2*np.sqrt(slack/(1000*Q))))
 slacks.append(slack)
scale=1e-6;rhs=[];blocks=[]
for L in factors:
 blocks.append(sparse.vstack([sparse.csr_matrix((1,m)),-sparse.csr_matrix(L*scale)]))
 rhs.extend([1.]+[0.]*m)
A=sparse.vstack(blocks,format='csc');q=np.zeros(m);q[-1]=-1.
settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1;settings.max_iter=150
settings.tol_gap_rel=1e-10;settings.tol_gap_abs=1e-10;settings.tol_feas=1e-10
res=clarabel.DefaultSolver(sparse.csc_matrix((m,m)),q,A,np.array(rhs),[clarabel.SecondOrderConeT(m+1) for _ in factors],settings).solve()
v=np.array(res.x)*scale
print('SOCP',res.status,'b',v[-1],'gain',v[-1]*np.pi**2/(4*n),'maxratio',max(np.linalg.norm(L@v) for L in factors),flush=True)
Qnew=1000*Q
def exact_check(vnum):
 for leaf,slack in zip(data['leaves'],slacks):
  re=[[0]*(m+1) for _ in range(m+1)];im=[[0]*(m+1) for _ in range(m+1)]
  for i,d in enumerate(leaf['d']):re[i][i]=2*T*d*1000
  re[m][m]=2*T*slack
  for w,(i,j) in zip(weights,combinations(range(n),2)):im[i][j]=Qnew*w
  for i,c in enumerate(data['c']):im[i][n]=-1000*T*c
  for i,c in enumerate(vnum):im[i][m]=-T*c
  for lev,(ang,tau) in enumerate(zip(leaf['path'],leaf['t'])):
   i,j=splits[tuple(leaf['path'][:lev])];a,b=vb.DIRECTIONS[ang]
   re[i][j]-=1000*tau*T*a;im[i][j]-=1000*tau*T*b
  vb.positive(re,im)
eps=1e-5
while True:
 vnum=[int(round(q*Qnew*(1-eps))) for q in v]
 try:exact_check(vnum);break
 except AssertionError:eps*=10;assert eps<.1
assert vnum[-1]>0
cnt,extra,rho0=vb.verify(src,oldfile);gain=Fraction(vnum[-1],4*n*Qnew);rho=rho0+gain
record=dict(base=str(src),base_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),parent=str(oldfile),parent_sha256=hashlib.sha256(oldfile.read_bytes()).hexdigest(),Q=Qnew,child_column=vnum,new_diagonals=slacks,old_rho=str(rho0),gain=str(gain),rho=str(rho),area=float(rho)*np.pi**2,epsilon=eps)
outfile.write_text(json.dumps(record,indent=2))
print('EXACT ancestor gain',gain,'times pi^2; total',rho,'times pi^2; area',record['area'],flush=True)
