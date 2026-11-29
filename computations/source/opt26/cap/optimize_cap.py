import numpy as np,json,sys
from pathlib import Path
from fractions import Fraction
from itertools import combinations
from scipy.linalg import cho_factor,cho_solve
sys.path.insert(0,str(Path(__file__).parent/'caps'))
from verify_cap import get_boundary,check
import os
basefile=Path(os.environ.get('GROMOV_OPT_BASE','oriented/joint_fixed-L2.json'))
z,edges=get_boundary(basefile);n=z['n']; W=np.zeros((n,n))
for (i,j),w in zip(combinations(range(n),2),edges): W[i,j]=w/z['T'];W[j,i]=-W[i,j]
Q=10**12; orig=json.loads(Path('caps/joint_fixed_cap.json').read_text())
sig=np.ones(n);sig[0]=-1
def optimal_co(d):
    D=2*d[:-1]
    a=D*sig+W@((W@sig)/D)
    coef=a*np.sqrt(2*d[-1]/np.dot(sig,a))
    return coef
def mat(d,co):
    H=np.diag(2*d).astype(complex);H[:-1,:-1]+=1j*W;H[:-1,-1]=-1j*co;H[-1,:-1]=1j*co
    return H
def save(d,co,where):
    f=np.floor(d*Q).astype('int64')
    c=np.rint(co*Q).astype('int64')
    Path(where).write_text(json.dumps({'d':f.tolist(),'c':c.tolist(),'lambda':Q},separators=(',',':')))
    return check(basefile,where)
if __name__=='__main__':
    co=np.array(orig['c'])/Q;d=np.array(orig['d'])/Q
    print('old d gap',1-sum(d),'eig',np.linalg.eigvalsh(mat(d,co))[:6],'base eig',np.linalg.eigvalsh(mat(d,co)[:-1,:-1])[:6])
    opt=optimal_co(d)
    print('old',sig@co,'fixed d best',sig@opt,'minimum eig',np.linalg.eigvalsh(mat(d,opt))[:6],'max c',np.max(abs(opt)))
    for q in [0.9999999,.99999,.9999,.999]:
        try: print('verified',q,save(d,q*opt,'caps/new_cap.json'));break
        except AssertionError: continue
