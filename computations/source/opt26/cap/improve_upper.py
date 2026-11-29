from finite_upper import *
def run():
 path=Path('caps/final/upper-two-atoms.json');data=json.loads(path.read_text()); best=Fraction(data['rho']);saved=np.array(data['offset'])/data['unit'];rng=np.random.default_rng(41)
 for t in np.r_[np.linspace(.23,.02,50),np.linspace(.01,.16,30)]:
    a=t*sig;m=1-t-1e-12
    def fun(e):
        p,dp=fg(a+e);q,dq=fg(a-e)
        return -(p+q)/2,-(dp-dq)/2
    seed=saved
    for noise in [0,.005,.025,.1]:
        x=np.clip(seed+rng.normal(0,noise,n),-m,m)
        res=minimize(fun,x,jac=True,method='L-BFGS-B',bounds=[(-m,m)]*n,options={'ftol':1.e-14,'maxiter':1200})
        rho,f=exact(t,res.x)
        if rho<best:best=rho;saved=res.x;path.write_text(json.dumps(f,separators=(',',':')));print('better',t,float(best)*np.pi**2,flush=True)
if __name__=='__main__':run()
