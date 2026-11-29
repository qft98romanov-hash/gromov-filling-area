from branch_tree import *
from scipy.optimize import minimize
def polish(B,G):
    d,V=np.linalg.eigh(G);R=np.random.default_rng(987);phases=[]
    for _ in range(14):
        raw=V@(np.maximum(d,0)**.5*(R.normal(size=len(d))+1j*R.normal(size=len(d))));phases.append(np.angle(raw))
    def fun(a):
        x=np.exp(1j*a);u=1j*B@x
        return (x.conj()@u).real/2,(x.conj()*u).imag
    return max(-minimize(fun,ph,jac=True,method='L-BFGS-B',options={'ftol':1e-14,'maxiter':500}).fun for ph in phases)
if __name__=='__main__':
 cap=json.loads(Path('caps/optimized_cap.json').read_text()); cols=np.array(cap['c'])*10; B=construct(cols/Q)
 cells=[]
 for h in range(10):
    obj,v,G=certify_numerically(B,cells,max_mu=1e-7)
    print(h,obj,np.round(np.linalg.eigvalsh(G)[-5:],2),polish(B,G),flush=True)
    score,_,pair=solve((cols,cells))
    if pair is None:break
    idx=max(range(8),key=lambda j:certify_numerically(B,cells+[(pair[0],pair[1],j)],max_mu=3e-7)[0])
    cells.append((pair[0],pair[1],idx))
