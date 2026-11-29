"""Optimize a common cap column across all conditional matrices."""
from pathlib import Path
from fractions import Fraction
import numpy as np,json,sys,copy
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.optimize import minimize
from torus_opt import W, sig,Q,construct
from conditional import details
from optimize_cap import basefile
from verify_branch import verify,DIRECTIONS

def fit(certname,out):
    z=json.loads(Path(certname).read_text());n=len(z['c'])
    splits={tuple(s['path']):s['pair'] for s in z['splits']}
    ell=[];cc=np.array(z['c'])/Q
    for leaf in z['leaves']:
        path=leaf['path'];cs=[(*splits[tuple(path[:j])],p) for j,p in enumerate(path)]
        d=leaf['d'];t=leaf['t']
        residue=(1000*(Q-sum(d))+sum(ta*(1306 if DIRECTIONS[an][0] and DIRECTIONS[an][1] else 923) for ta,(_,_,an) in zip(t,cs)))//1000
        d[-1]+=max(0,residue)
        H=1j*W/2+np.diag(np.array(d[:-1])/Q)
        for (i,j,r,cut),tau in zip(details(cs),t):
            if j==n:raise ValueError('column-dependent angular cut')
            H[i,j]-=r*tau/Q;H[j,i]-=r.conjugate()*tau/Q
        inv=cho_solve(cho_factor(H,lower=True),np.eye(n)).real
        # Off-diagonal entry with the extra coordinate is -i c/2.
        ell.append(inv/(4*d[-1]/Q))
    ell=np.array(ell);l=len(ell)
    u,V=np.linalg.eigh(ell.mean(axis=0));T=(V*(1/np.sqrt(u)))@V.T
    O=T@sig;G=T@ell@T
    scale=np.linalg.norm(O);O/=scale
    def dual(lam):
        A=np.tensordot(lam,G,axes=1);y=np.linalg.solve(A,O)
        return y@O, -np.einsum('i,aij,j->a',y,G,y)
    result=minimize(dual,np.full(l,1/l),jac=True,method='SLSQP',constraints=[{'type':'eq','fun':lambda p:p.sum()-1,'jac':lambda p:np.ones(l)}],bounds=[(1e-10,1)]*l,options={'ftol':1e-13,'maxiter':1000})
    lam=result.x;v=np.linalg.solve(np.tensordot(lam,G,axes=1),O);col=T@v
    col/=np.sqrt(np.max(np.einsum('i,aij,j->a',col,ell,col)))
    print('old new',sig@cc,sig@col, result.message,flush=True)
    for shrink in [1-1e-7,1-1e-6,.99999,.9999,.999]:
        z['c']=np.rint(col*shrink*Q).astype('int64').tolist()
        Path(out).write_text(json.dumps(z,separators=(',',':')))
        try: 
            nleaf,extra,rho=verify(basefile,out)
            print('exact',nleaf,extra,rho,float(rho)*np.pi**2,flush=True);return
        except AssertionError:pass
    raise ValueError('failed certification')
if __name__=='__main__':fit(*sys.argv[1:])
