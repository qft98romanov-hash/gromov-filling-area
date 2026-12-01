"""Exact certificate: Elliott's fixed 96-pair boundary action cannot improve
under any real PSD correlation Schur multiplier on its 9216 (anchor, bin) nodes.

Author data: Robin Elliott, hexagon:2611.01488v1, snapshot
7125c395d135aa86b8dd447774d25e5e0c7c681e (CC BY 4.0).
The proof is entirely integer/rational; floating-point cosine is used only to
propose integers which are then bounded using Machin's identity and Taylor sums.
"""
from fractions import Fraction as F
from math import factorial, cos, pi
from pathlib import Path
import hashlib, json, numpy as np

ROOT=Path(__file__).resolve().parents[1]
W=np.load(ROOT/'elliott/weights96.npy')
n,m=W.shape[:2]
assert n==m==96 and W.shape==(96,96,96)
assert int(W.min()) > -(2**30) and int(W.max()) < 2**30
a,b=np.indices((m,m)); H=np.zeros_like(W,dtype=np.int64)
for d in range(1,n):
 c=sum(((abs(a+x-b-y)<=d)&(abs(a+x+b+y-m)<=m-d)).astype(np.int64) for x in (0,1) for y in (0,1))
 H[d]=W[d]*np.maximum(0,c-2)
assert np.array_equal(H,H.transpose(0,2,1))
assert np.array_equal(H,H[:,::-1,::-1])
assert np.array_equal(H[1:],H[:0:-1,:,::-1])
r=m//2; E=H[:,:r,:r]+H[:,:r,:r-1:-1]; O=H[:,:r,:r]-H[:,:r,:r-1:-1]
row=H.sum(axis=(0,2))[:r]
Es=E.sum(axis=0)
assert np.all(Es>=0) and np.array_equal(Es.sum(axis=1),row)

# Alternating arctangent series: interval containing atan(1/q).
def atan_interval(q,N=60):
 s=sum(((-1)**j*F(1,(2*j+1)*q**(2*j+1)) for j in range(N)),F(0))
 t=(-1)**N*F(1,(2*N+1)*q**(2*N+1))
 return min(s,s+t),max(s,s+t)
a0,a1=atan_interval(5); b0,b1=atan_interval(239)
p0,p1=16*a0-4*b1,16*a1-4*b0
assert F(3)<p0<p1<F(22,7)
Q=2**20
C=[]
for k in range(193):
 # Reduce cos(k*pi/96) to + or - cos(j*pi/96), j in [0,48].
 t=k%192
 if t>96:t=192-t
 sign=1
 if t>48:t=96-t;sign=-1
 x=F(t,96)*(p0+p1)/2
 # cos(x) alternating series has decreasing terms after the constant here.
 N=24
 s=sum(((-1)**j*x**(2*j)/factorial(2*j) for j in range(N)),F(0))
 nextterm=(-1)**N*x**(2*N)/factorial(2*N)
 delta=F(t,96)*(p1-p0)/2 # |cos(x)-cos(true)| <= |x-true|
 lo,hi=min(s,s+nextterm)-delta,max(s,s+nextterm)+delta
 if sign<0:lo,hi=-hi,-lo
 c=round(Q*cos(k*pi/96))
 assert F(c-1,Q)<=lo<=hi<=F(c+1,Q)
 C.append(c)

# Exact integer Schur certificate, with a conservative integer rounding allowance.
def positive_definite(A):
 A=A.astype(object)
 pivots=[]
 for k in range(len(A)):
  p=int(A[k,k]);pivots.append(p)
  assert p>0, ('nonpositive exact pivot',k,p)
  rem=len(A)-k-1
  if rem==0:break
  x=A[k+1:,k]
  rounded=(x[:,None]*x[None,:]+p//2)//p
  A[k+1:,k+1:]-=rounded
  for j in range(k+1,len(A)):A[j,j]-=rem
 return min(pivots)

records=[]
for parity,arr in [('even',E),('odd',O)]:
 # The other half of the anchor modes has the same real symbol.
 for k in range(n):
  if parity=='even' and k==0:continue
  coeff=np.array([C[((2*k+(parity=='odd'))*d)%192] for d in range(n)],dtype=np.int64)
  # Rounding cosine by at most 1/Q gives this operator-norm bound before /Q.
  error=int(np.abs(arr).sum(axis=(0,2)).max())
  # Certify no overflow in the following int64 matrix construction.
  maxarr=max(abs(int(arr.min())),abs(int(arr.max())))
  assert n*Q*maxarr + Q*max(abs(int(row.min())),abs(int(row.max()))) + error < 2**63
  A=Q*np.diag(row)-np.tensordot(coeff,arr,axes=1)-error*np.eye(r,dtype=np.int64)
  assert np.array_equal(A,A.T)
  pivot=positive_definite(A)
  records.append({'parity':parity,'k':k,'rounding_operator_bound':error,'minimum_integer_pivot':pivot})
print('PASS: exact antipodal symmetries, 193 rigorous cosine enclosures, 191 positive-definite Fourier blocks; even k=0 is a nonnegative graph Laplacian.',flush=True)
print('Minimum exact pivot:',min(x['minimum_integer_pivot'] for x in records),flush=True)
result={'status':'PASS','n':n,'m':m,'nodes':n*m,'cosine_scale':Q,'sha256_npy':hashlib.sha256((ROOT/'elliott/weights96.npy').read_bytes()).hexdigest(),'nontrivial_blocks':records,'conclusion':'The fixed-table boundary action is globally maximal at Q=11^T among real PSD correlation Schur multipliers on anchor/bin states.'}
(ROOT/'audit/correlation_limit_exact.json').write_text(json.dumps(result,indent=2))
