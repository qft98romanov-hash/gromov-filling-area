"""Second exact positivity test. The search for an integer Gram factor uses NumPy."""
from pathlib import Path
from itertools import combinations
import sys,json
import numpy as np
from verify_branch import verify as inputs, get_boundary, DIRECTIONS

def exact_prod(left,right):
    assert left.shape[1]<=113 and right.shape[1]<=113
    assert np.all(np.abs(left)<(1<<48)) and np.all(np.abs(right)<(1<<48))
    radix=1<<25;a,b=np.divmod(left,radix);c,d=np.divmod(right,radix)
    return ((a@c.T).astype(object)*radix+(a@d.T+b@c.T).astype(object))*radix+(b@d.T).astype(object)

def certify(h,k):
    n=len(h);unit=1<<max(map(int,np.diag(h))).bit_length()
    H=(np.asarray(h,dtype=float)+1j*np.asarray(k,dtype=float))/unit
    min_eig=np.linalg.eigvalsh(H)[0]
    L=np.linalg.cholesky(H-.7*min_eig*np.eye(n))
    q=1<<47
    x=np.rint(L.real*q).astype(np.int64);y=np.rint(L.imag*q).astype(np.int64)
    R=h*q**2-(exact_prod(x,x)+exact_prod(y,y))*unit
    P=exact_prod(y,x);I=k*q**2-(P-P.T)*unit
    assert np.all(2*np.diag(R)>np.sum(abs(R)+abs(I),axis=1))

def check(basefile,phasefile):
    base,ed=get_boundary(basefile);A=json.loads(Path(phasefile).read_text());n=base['n'];T=base['T'];Q=A['Q'];c=A['c'];sp={tuple(x['path']):x['pair'] for x in A['splits']}
    for leaf in A['leaves']:
        d=leaf['d'];path=leaf['path']
        h=np.diag(np.array([2*T*x for x in d],dtype=object));k=h*0
        for (i,j),w in zip(combinations(range(n),2),ed):
            k[i,j]=Q*w;k[j,i]=-k[i,j]
        for i,co in enumerate(c):k[i,n]=-co*T;k[n,i]=-k[i,n]
        for idx,(ang,t) in enumerate(zip(path,leaf['t'])):
            i,j=sp[tuple(path[:idx])];a,b=DIRECTIONS[ang]
            h[i,j]-=t*T*a;h[j,i]=h[i,j];k[i,j]-=t*T*b;k[j,i]=-k[i,j]
        certify(h,k)
    print('Exact integer Gram-residual positivity',len(A['leaves']))
if __name__=='__main__':check(*sys.argv[1:])
