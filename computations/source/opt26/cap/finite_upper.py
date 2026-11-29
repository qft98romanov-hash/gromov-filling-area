"""Two-point rational distribution upper bounds for one boundary cap at fixed base W."""
from optimize_cap import *
from scipy.optimize import minimize
import math
from decimal import Decimal, getcontext
def fg(x):
 y=np.sqrt(np.maximum(1-x*x,1e-25));u=W@x
 return np.abs(u)@y, W.T@(np.sign(u)*y)-abs(u)*x/y
def exact(t,offset):
    unit=10**7; t_num=round(t*unit);si=np.array(sig,dtype=int).tolist()
    e=[min(unit-t_num,max(t_num-unit,round(u*unit))) for u in offset];spectra=[]
    vals=[]
    for side in [1,-1]:
        x=[t_num*s+side*u for s,u in zip(si,e)]
        u=[0]*n
        for (i,j),wt in zip(combinations(range(n),2),edges):u[j]+=x[i]*wt;u[i]-=x[j]*wt
        y=[int(np.sign(v))*math.isqrt(unit*unit-w*w) for v,w in zip(u,x)]
        vals.append(Fraction(sum(v*yy for v,yy in zip(u,y)),z['T']*unit*unit))
        spectra.append((x,y))
    ss=sum(vals)/2;cap=(1-ss)/Fraction(t_num,unit)
    rho=Fraction(z['rho'])+cap/(2*n)
    return rho,{'unit':unit,'t_num':t_num,'offset':e,'rho':str(rho)}
def run(path):
 best=np.inf;rng=np.random.default_rng(58292322)
 for t in [.72,.7,.75,.65,.6,.5,.4,.3,.2,.8,.1]:
    for step in range(20):
        a=t*sig
        def fun(e):
            p,dp=fg(a+e);m,dm=fg(a-e)
            return -0.5*(p+m),-0.5*(dp-dm)
        m=1-t-1e-9
        res=minimize(fun,rng.uniform(-m,m,n),jac=True,method='L-BFGS-B',bounds=[(-m,m)]*n,options={'maxiter':400,'ftol':1.e-13})
        rho,f=exact(t,res.x)
        if float(rho)<best:
            best=float(rho);Path(path).write_text(json.dumps(f,separators=(',',':')))
            print(t,step,best*np.pi**2,rho,flush=True)
if __name__=='__main__':run('caps/final/upper-two-atoms.json')
