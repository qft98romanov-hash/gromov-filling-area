from torus_opt import *
from scipy.optimize import minimize
def value(B,N):
    rng=np.random.default_rng(138);best=-1;ba=None
    def fun(a):
        x=np.exp(1j*a);u=1j*B@x
        return (x.conj()@u).real/2,(x.conj()*u).imag
    for _ in range(N):
        a=rng.uniform(0,np.pi*2,len(B))
        r=minimize(fun,a,jac=True,method='L-BFGS-B',options={'ftol':1.e-13,'gtol':1.e-8,'maxiter':300})
        if -r.fun>best:best=-r.fun;ba=r.x
    return best,ba
if __name__=='__main__':
 co=np.array(json.loads(Path('caps/optimized_cap.json').read_text())['c'])/Q
 for factor in [0,1,5,10,20,30]:
    B=construct(co*factor);best,ph=value(B,30)
    print(factor,best,flush=True)
