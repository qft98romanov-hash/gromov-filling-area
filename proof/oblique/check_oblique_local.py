"""Pure integer recheck of a guaranteed descent on one entire profile cell."""
from pathlib import Path
import json,sys
from fractions import Fraction as F
from itertools import combinations
from math import lcm
f=json.loads(Path(sys.argv[1]).read_text())
n=f['n'];t=f['scale'];d=f['diagonal'];assert n==14 and len(d)==n and min(d)>0
# The three potentially low slope tests cannot occur simultaneously in pairs.
gr=f['bin_ticks'];labels=f['cell'];a=[gr[k] for k in labels];b=[gr[k+1] for k in labels];a.append(-b[0]);b.append(-a[0])
assert f['sensors']==[11,12,13] and f['q']=='1/2'
assert a[11:15]==[0,8,16,24] and b[11:15]==[8,16,24,32]
def matrix(tests):
    B=[[F(0) for _ in range(n)] for _ in range(n)]
    for w,(i,j) in zip(f['weights'],combinations(range(n),2)):
        B[i][j]=F(w,t);B[j][i]=-B[i][j]
    for i,j,c,hit in zip(f['sensors'],f['targets'],f['coefs'],tests):
        scalar=F(f['lam'])*F(c)*(hit-F(f['q']))
        for u,sg in [(i,-1),((i+1)%n,1 if i<n-1 else -1)]:
            B[u][j]+=scalar*sg;B[j][u]-=scalar*sg
    return B

def positive(q,w):
    # Exact fraction-free Hermitian elimination. The real and imaginary parts
    # of each determinantal minor share one positive previous denominator.
    diag=[q*F(v,t) for v in d]
    scale=lcm(*(x.denominator for x in diag),*(x.denominator for r in w for x in r),2)
    re=[[0]*n for _ in range(n)];im=[[int(scale*x) for x in r] for r in w]
    for k in range(n):re[k][k]=int(2*scale*diag[k])
    den=1
    for k in range(n):
        p=re[k][k]
        if p<=0:return p
        for a in range(k+1,n):
            for b in range(a,n):
                ac,bc=re[k][a],im[k][a];u,v=re[k][b],im[k][b]
                z,r=divmod(p*re[a][b]-(ac*u+bc*v),den);assert r==0
                y,r=divmod(p*im[a][b]-(ac*v-bc*u),den);assert r==0
                re[a][b]=z;im[a][b]=y
        den=p
    return den
baseline=F(f['lower_baseline']);upper=F(f['upper'])
# Use coefficients with hit=q to recover the initial weight matrix.
w0=matrix([F(f['q'])]*3);assert positive(baseline,w0)<0
for s in ([0,0,0],[1,0,0],[0,1,0],[0,0,1]):
    assert positive(upper,matrix(s))>0
assert upper<baseline
print('initial spectral value >',baseline,'; every subcell spectral value <',upper)
