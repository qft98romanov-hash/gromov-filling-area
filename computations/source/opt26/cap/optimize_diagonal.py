from optimize_cap import *
from scipy.linalg import cho_factor, cho_solve, solve, LinAlgError
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

u2=(W@sig)**2
def objective(x,mu,derivative):
    a=1-x.sum();b=2*x.sum()-(u2/(2*x)).sum()
    if a<=0 or b<=0 or np.min(x)<=0: return -np.inf
    try: C,lower=cho_factor(np.diag(2*x)+1j*W,lower=True)
    except LinAlgError: return -np.inf
    val=.5*np.log(2*a*b)+2*mu*np.log(np.real(np.diag(C))).sum()
    if not derivative:return val
    z=cho_solve((C,lower),np.eye(n))
    db=2+u2/(2*x*x)
    g=.5*(db/b-1/a)+2*mu*np.real(z.diagonal())
    nh=.5*(1/a**2+np.outer(db,db)/(b*b)+np.diag(u2/(x**3*b)))+4*mu*abs(z)**2
    return val,g,nh

def run(x):
    best=0
    for mu in [0.1,.03,.01,.003,.001,.0003,.0001,.00003,.00001,.000003,.000001,3e-7,1e-7,3e-8,1e-8,3e-9]:
        for i in range(100):
            val,g,nh=objective(x,mu,True)
            step=solve(nh,g,assume_a='pos'); dg=np.dot(g,step)
            if dg<1e-16:break
            alpha=1
            while alpha>1e-12:
                if objective(x+alpha*step,mu,False)>=val+.01*alpha*dg: break
                alpha/=2
            if alpha<=1e-12:break
            x=x+alpha*step
        d=np.r_[x,1-x.sum()]
        c=optimal_co(d);eig=np.linalg.eigvalsh(np.diag(2*x)+1j*W)[0]
        print(mu,i,np.dot(sig,c),eig,flush=True)
        if np.dot(sig,c)>best:
            for shrink in [1-1e-9,1-1e-8,1-1e-7,1-1e-6,1-1e-5]:
                try:
                    extra,rho=save(d,c*shrink,'caps/diagonal_candidate.json')
                    if float(extra)>best:
                        best=float(extra);Path('caps/optimized_cap.json').write_bytes(Path('caps/diagonal_candidate.json').read_bytes());print('exact',extra,rho,float(rho)*np.pi**2,flush=True)
                    break
                except AssertionError: pass
    return x
if __name__=='__main__':run(np.array(orig['d'][:-1])/Q)
