"""Logdet search for conditional diagonal certificates. Certification is separate."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve,solve,LinAlgError
import warnings
warnings.filterwarnings("ignore",category=RuntimeWarning)
warnings.filterwarnings("ignore",message="Ill-conditioned matrix")
DIRECTIONS=[(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]

def details(cells):
    vals=[]
    for i,j,index in cells:
        a,b=DIRECTIONS[index];cut=1.306 if a and b else .923
        vals.append((i,j,(a+1j*b)/2,cut))
    return vals

def certify_numerically(B,cells,max_mu=1e-7, stop=0.999995):
    m=len(B); k=len(cells); rs=np.arange(m); terms=details(cells)
    cut=np.array([x[3] for x in terms]);us=np.array([x[0] for x in terms],dtype=int)
    vs=np.array([x[1] for x in terms],dtype=int);co=np.array([x[2] for x in terms],dtype=complex)
    def val(v,mu,der):
        ds=v[:m];ts=v[m:]
        if np.any(ts<=0):return np.inf
        H=1j*B/2
        H[rs,rs]=ds;H[us,vs]-=co*ts;H[vs,us]-=co.conj()*ts
        try:C,lower=cho_factor(H,lower=True)
        except LinAlgError:return np.inf
        f=ds.sum()-cut@ts-mu*(2*np.log(C.diagonal().real).sum()+np.log(ts).sum())
        if not der:return f
        inv=cho_solve((C,lower),np.eye(m))
        g=np.r_[1-mu*inv.diagonal().real,-cut+mu*(2*(co*inv[vs,us]).real-1/ts)]
        Hess=np.zeros((m+k,m+k));Hess[:m,:m]=abs(inv)**2
        for h,(i,j,r,c) in enumerate(terms):
            S=r*np.outer(inv[:,i],inv[j,:])+r.conjugate()*np.outer(inv[:,j],inv[i,:])
            Hess[:m,m+h]=-S.diagonal().real;Hess[m+h,:m]=Hess[:m,m+h]
            Hess[m:,m+h]=2*(co*S[vs,us]).real
            Hess[m+h,m+h]+=1/ts[h]**2
        return f,g,Hess*mu,inv
    v=np.r_[np.abs(B).sum(axis=1)/2+0.006,np.full(k,.001)]
    path=[.003,.001,.0003,.0001,3e-5,1e-5,3e-6,1e-6,3e-7,1e-7,3e-8,1e-8,3e-9,1e-9]
    for mu in [j for j in path if j>=max_mu]:
        for _ in range(50):
            p=val(v,mu,True)
            if not isinstance(p,tuple):raise ArithmeticError('lost positive definiteness')
            f,g,H,inv=p
            current=v[:m].sum()-cut@v[m:]
            if current < stop: return current,v,inv*mu
            try:step=solve(H,-g,assume_a='pos')
            except LinAlgError:break
            dg=step@g
            if -dg<5e-16:break
            alpha=1.
            while alpha>1e-8:
                trial=v+step*alpha
                if val(trial,mu,False)<=f+.01*alpha*dg:break
                alpha/=2
            if alpha<=1e-8:break
            v=trial
    return v[:m].sum()-cut@v[m:],v,inv*mu
