"""Independent exact check of midpoint certificate via a rational Gram factor.
Numerical Cholesky proposes the factor. The final residual test uses integers only.
"""
import json,hashlib
from pathlib import Path
import numpy as np
import mpmath as mp
ROOT=Path(__file__).resolve().parents[1];path=ROOT/'enhancement/midpoint_certificate.json'
obj=json.loads(path.read_text());n=obj['n'];m=n+1;Q=obj['Q'];DEN=obj['norm_denominator'];S=2*Q*DEN
R=[[0]*m for _ in range(m)];I=[[0]*m for _ in range(m)]
for i in range(m):R[i][i]=2*DEN*obj['d'][i]
k=0
for i in range(n):
 for j in range(i+1,n):
  I[i][j]=Q*obj['weight_numerators'][k];I[j][i]=-I[i][j];k+=1
for i in range(n):I[i][n]=-DEN*obj['c'][i];I[n][i]=-I[i][n]
# Independent source consistency: the local matrix is reconstructed from the published table.
TAB=np.load(ROOT/'elliott/weights96.npy');row=obj['source_profile'];check=[]
for i in range(n):
 for j in range(i+1,n):check.append(int(TAB[j-i,row[i],row[j]]))
assert check==obj['weight_numerators']
assert len(obj['d'])==m and sum(obj['d'])<=Q
mp.mp.dps=70;delta=mp.mpf('1e-14');T=10**35
H=mp.matrix([[mp.mpc(R[i][j],I[i][j])/S-(delta if i==j else 0) for j in range(m)] for i in range(m)])
L=mp.cholesky(H)
A=[[int(mp.nint(L[i,j].real*T)) for j in range(m)] for i in range(m)]
B=[[int(mp.nint(L[i,j].imag*T)) for j in range(m)] for i in range(m)]
min_margin=None
for i in range(m):
 row_off=0;diag=None
 for j in range(m):
  re=sum(A[i][k]*A[j][k]+B[i][k]*B[j][k] for k in range(min(i,j)+1))
  im=sum(B[i][k]*A[j][k]-A[i][k]*B[j][k] for k in range(min(i,j)+1))
  rr=R[i][j]*T*T-S*re;ii=I[i][j]*T*T-S*im
  if i==j:
   assert ii==0;diag=rr
  else:row_off+=abs(rr)+abs(ii)
 margin=diag-row_off
 assert margin>0, (i,margin)
 min_margin=margin if min_margin is None else min(min_margin,margin)
result={'pass':True,'method':'rational Gram factor plus strictly diagonally dominant Hermitian residual','dimension':m,'matrix_denominator':S,'gram_denominator':T,'minimum_integer_margin':min_margin,'margin_normalized':str(mp.mpf(min_margin)/(S*T*T)),'certificate_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
(ROOT/'audit/midpoint_gram_checked.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
