from optimize_cap import *
from scipy.linalg import cho_factor,cho_solve,solve,LinAlgError
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
def construct(co):
    return np.block([[W,-co[:,None]],[co[None,:],np.zeros((1,1))]])
def barrier(B, cond=None, final=3e-8, start=None):
    m=len(B); rows=np.arange(m)
    if cond:
        i,j,a,b,cut=cond
        R=np.zeros((m,m),complex); R[i,j]=(a+1j*b)/2;R[j,i]=R[i,j].conjugate()
    else:
        R=np.zeros((m,m),complex);cut=0.0
    def val(v,mu,der):
        ds=v[:-1];t=v[-1]
        if t<=0:return float('inf')
        H=1j*B/2 -t*R; H[rows,rows]=ds
        try: C,lower=cho_factor(H,lower=True)
        except LinAlgError: return float('inf')
        f=ds.sum()-cut*t-mu*(2*np.log(C.diagonal().real).sum()+np.log(t))
        if not der:return f
        inv=cho_solve((C,lower),np.eye(m))
        if cond:
            # inv R inv = S, R has two nonzero entries
            S=R[i,j]*np.outer(inv[:,i],inv[j,:])+R[j,i]*np.outer(inv[:,j],inv[i,:])
            cross=-S.diagonal().real
            tgrad=2*(R[i,j]*inv[j,i]).real
            tt=2*(R[i,j]*S[j,i]).real+1/t**2
        else:
            cross=np.zeros(m);tgrad=0;tt=1/t**2
        reg=1.*(not cond)
        f+=reg*t
        return f,np.r_[1.-mu*inv.diagonal().real,-cut+mu*(tgrad-1/t)+reg],mu*np.block([[abs(inv)**2,cross[:,None]],[cross[None,:],np.array([[tt]])]]),inv
    if start is None:
        d=np.abs(B).sum(axis=1)/2+.005;v=np.r_[d,.001]
    else:v=start
    path=[.003,.001,.0003,.0001,3e-5,1e-5,3e-6,1e-6,3e-7,1e-7,3e-8,1e-8,3e-9,1e-9,3e-10,1e-10,3e-11]
    for mu in [m for m in path if m>=final]:
        for count in range(55):
            try:f,g,H,Binv=val(v,mu,True);step=solve(H,-g,assume_a='pos')
            except (LinAlgError,TypeError):
                break
            dg=g@step
            if -dg<1e-16:break
            alpha=1
            while alpha>1e-9:
                w=v+alpha*step
                if val(w,mu,False)+(0 if cond else w[-1])<=f+.05*alpha*dg:break
                alpha*=.5
            if alpha<=1e-9:break
            v=w
    return v[:-1].sum()-cut*v[-1],v,Binv*mu
if __name__=='__main__':
 co=np.array(json.loads(Path('caps/optimized_cap.json').read_text())['c'])/Q
 B=construct(co*10)
 val,v,gram=barrier(B,None,final=3e-8)
 print('base',val,np.min(gram.diagonal().real),np.max(gram.diagonal().real))
 for i in (0,1,2,3,8,24,n):
    scores=[(abs(B[i,j])*(1-abs(gram[i,j])),i,j,round(abs(gram[i,j]),4),round(B[i,j],4)) for j in range(i+1,n+1)]
    if scores:print('pairs',max(scores))
 print('grams top',np.linalg.eigvalsh(gram)[-6:])
