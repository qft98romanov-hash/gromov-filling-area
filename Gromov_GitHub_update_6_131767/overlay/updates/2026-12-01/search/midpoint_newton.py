"""Complex Hermitian Newton method; numerical search only, not the verifier."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json
from scipy.linalg import cho_factor,cho_solve,solve
from midpoint_constants import W,N,ROOT,DEN,TAB,row,ii,jj

def invlog(H):
    try:
        f=cho_factor(H,lower=True,check_finite=False)
        Q=cho_solve(f,np.eye(len(H)),check_finite=False)
        ld=2*np.log(f[0].diagonal().real).sum()
        return Q,ld
    except np.linalg.LinAlgError:return None,None

def diagonal():
    d=abs(W).sum(1)/2+.01
    for mu in [1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10]:
        for it in range(100):
            H=np.diag(d)+.5j*W;Q,ld=invlog(H)
            g=1-mu*Q.diagonal().real;A=mu*abs(Q)**2
            step=solve(A,-g,assume_a='pos',check_finite=False)
            dec=-g@step
            if dec<1e-17:break
            old=d.sum()-mu*ld;alpha=1
            for ls in range(70):
                dn=d+alpha*step;_,ldn=invlog(np.diag(dn)+.5j*W)
                if ldn is not None and dn.sum()-mu*ldn<old-.01*alpha*dec:break
                alpha*=.5
            d=dn
        print('diag',mu,it,d.sum(),np.linalg.eigvalsh(np.diag(d)+.5j*W)[0],flush=True)
    return d

def makeH(d,c):
    m=N+1
    H=np.zeros((m,m),complex);H[:N,:N]=.5j*W
    H[np.arange(N),np.arange(N)]=d
    H[N,N]=1-d.sum();H[:N,N]=-.5j*c;H[N,:N]=.5j*c
    return H

def main():
    d=diagonal();np.save(ROOT/'enhancement/boundary_diag.npy',d)
    if d.sum()>=1:raise RuntimeError('No diagonal slack')
    d+=(1-d.sum())/(2*N);c=np.zeros(N);a=np.ones(N);a[0]=-1
    for mu in [1e-3,2e-4,4e-5,8e-6,1.6e-6,3.2e-7,6.4e-8,1.28e-8,2.56e-9,5.12e-10]:
        for it in range(100):
            H=makeH(d,c);Q,ld=invlog(H)
            if Q is None:raise RuntimeError('lost positive definiteness')
            R=Q[:N,:N];q=Q[:N,N];t=Q[N,N].real
            gd=-mu*(R.diagonal().real-t);gc=-a+mu*q.imag;g=np.r_[gd,gc]
            dd=mu*(abs(R)**2-abs(q[:,None])**2-abs(q[None,:])**2+t*t)
            dc=mu*((R*q.conj()[:,None]).imag+t*q.imag[None,:])
            cc=mu/2*(t*R-np.outer(q,q)).real
            HH=np.block([[dd,dc],[dc.T,cc]])
            try:step=solve(HH,-g,assume_a='pos',check_finite=False)
            except np.linalg.LinAlgError:step=np.linalg.lstsq(HH,-g,rcond=1e-13)[0]
            dec=-g@step
            if dec<1e-16:break
            old=-a@c-mu*ld;alpha=1
            for ls in range(70):
                dn=d+alpha*step[:N];cn=c+alpha*step[N:];_,ldn=invlog(makeH(dn,cn))
                if ldn is not None and -a@cn-mu*ldn<old-.01*alpha*dec:break
                alpha*=.5
            if ls==69:break
            d,c=dn,cn
        print('col',mu,it,'score',a@c,'gain',np.pi**2*(a@c)/(2*N),'last',1-d.sum(),flush=True)
        obj={'score':float(a@c),'area_gain':float(np.pi**2*(a@c)/(2*N)),
          'trace':1.,'min_eigenvalue':float(np.linalg.eigvalsh(makeH(d,c))[0]),
          'd':np.r_[d,1-d.sum()].tolist(),'c':c.tolist(),'norm_denominator':DEN,
          'weight_numerators':TAB[jj-ii,row[ii],row[jj]].tolist()}
        (ROOT/'enhancement/midpoint_float.json').write_text(json.dumps(obj,indent=2))

if __name__=='__main__':main()
