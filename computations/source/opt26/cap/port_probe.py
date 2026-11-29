from torus_opt import construct
from verify_branch import DIRECTIONS
from pathlib import Path
import numpy as np,json
from scipy.linalg import cho_factor,cho_solve
def matrices(parent):
    p=json.loads(Path(parent).read_text());c=np.array(p['c'])/p['Q'];n=len(c);B=construct(c)
    spl={tuple(s['path']):s['pair'] for s in p['splits']};Q=p['Q'];vals=[]
    for leaf in p['leaves']:
        H=.5j*B+np.diag(np.array(leaf['d'])/Q);gap=1.-sum(leaf['d'])/Q
        for ix,(ang,t) in enumerate(zip(leaf['path'],leaf['t'])):
            i,j=spl[tuple(leaf['path'][:ix])];a,b=DIRECTIONS[ang];val=t/Q*(a+1j*b)/2;H[i,j]-=val;H[j,i]-=val.conjugate();gap+=t/Q*(1.306 if a and b else .923)
        vals.append((H,gap))
    return vals
def port(H,ids):
    other=[j for j in range(len(H)) if j not in ids]
    T=H[np.ix_(ids,other)]
    P=H[np.ix_(ids,ids)]-T@cho_solve(cho_factor(H[np.ix_(other,other)],lower=True),T.T.conj())
    return (P+P.T.conj())/2
if __name__=='__main__':
 import sys
 vals=matrices(sys.argv[1]);n=len(vals[0][0])-1
 A=np.array([port(H,[0,n]) for H,_ in vals]);B=np.array([port(H,[n,1]) for H,_ in vals])
 allK=(A[:,None,:,:]+B[None,:,:,:])/2
 w=np.linalg.eigvalsh(allK)[:,:,0]; print('worst',np.unravel_index(w.argmin(),w.shape),'minimum eig',np.min(w),np.percentile(w,[1,10,50,90]))
 print('port finite min',np.linalg.eigvalsh(A).min(),np.linalg.eigvalsh(B).min());inds=np.unravel_index(w.argmin(),w.shape);print(A[inds[0]],B[inds[1]])
