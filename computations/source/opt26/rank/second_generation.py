"""Add two quarter-point caps inside each midpoint cap using exact PSD margin."""
import sys,json,hashlib,copy
from fractions import Fraction
from pathlib import Path
from itertools import combinations
import numpy as np
base=Path(__file__).resolve().parent
phase_dir=base.parent/'cap';sys.path.insert(0,str(phase_dir))
import verify_branch as vb
src=Path(sys.argv[1]);oldfile=Path(sys.argv[2]);out=Path(sys.argv[3])
data=json.loads(oldfile.read_text());old,weights=vb.get_boundary(src)
n=old['n'];m=n+1;T=old['T'];Q=data['Q']
splits={tuple(s['path']):s['pair'] for s in data['splits']}
def matrix(leaf,scale=1,k=0):
 re=[[0]*m for _ in range(m)];im=[[0]*m for _ in range(m)]
 for i,d in enumerate(leaf['d']):re[i][i]=2*T*(d*scale-2*k)
 for w,(i,j) in zip(weights,combinations(range(n),2)):im[i][j]=Q*w*scale
 for i,c in enumerate(data['c']):im[i][n]=-T*c*scale
 for lev,(ang,tau) in enumerate(zip(leaf['path'],leaf['t'])):
  i,j=splits[tuple(leaf['path'][:lev])];a,b=vb.DIRECTIONS[ang]
  assert j<n  # phase conditions involve only the old distance coordinates
  re[i][j]-=tau*T*a*scale;im[i][j]-=tau*T*b*scale
 return re,im
minimum=np.inf
for leaf in data['leaves']:
 re,im=matrix(leaf)
 H=(np.array(re,dtype=float)+1j*np.array(im,dtype=float))/(2*T*Q)
 H=np.triu(H)+np.triu(H,1).conj().T
 minimum=min(minimum,np.linalg.eigvalsh(H)[0])
scale=1
while minimum*Q*scale<8:scale*=10
k=max(1,int(np.floor(minimum*Q*scale*.49)))
while True:
 try:
  for leaf in data['leaves']:
   re,im=matrix(leaf,scale,k);vb.positive(re,im)
  break
 except AssertionError:
  k//=2
  if not k:scale*=10;k=1
delta=Fraction(k,Q*scale)
cnt,extra,rho0=vb.verify(src,oldfile)
rho=rho0+delta/2
record=dict(base=str(src),base_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),parent=str(oldfile),parent_sha256=hashlib.sha256(oldfile.read_bytes()).hexdigest(),Q=Q,scale=scale,k=k,delta=str(delta),old_rho=str(rho0),rho=str(rho),leaves=cnt,area=float(rho)*np.pi**2)
out.write_text(json.dumps(record,indent=2))
print('Strict matrix eigen estimate',minimum,'scale',scale,'k',k,flush=True)
print('EXACT second generation',rho,'times pi^2; gain',delta/2,'times pi^2; area',record['area'],flush=True)
