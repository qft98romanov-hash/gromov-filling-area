"""Screen exact PSD constraints with a batched log-determinant barrier."""
import numpy as np,sys,os,time
from scipy import sparse
from geom import profiles
from search import solve
from itertools import combinations

def diagonal(w,patterns, start_mu=.08, end=.00001):
    m=len(patterns); n=1+int((2*patterns.shape[1])**.5)
    pairs=np.triu_indices(n,1)
    W=np.zeros((m,n,n),dtype=complex)
    W[:,pairs[0],pairs[1]]=1j*w[patterns]/2
    W=W+np.swapaxes(W.conj(),1,2)
    idx=np.arange(n)
    d=np.abs(W).sum(axis=2)+start_mu
    for mu in np.geomspace(start_mu,end,int(np.ceil(np.log(start_mu/end)/np.log(5)))+1):
        for iteration in range(12):
            W[:,idx,idx]=d
            inv=np.linalg.inv(W)
            grad=mu*inv[:,idx,idx].real-1.
            step=np.linalg.solve(mu*np.abs(inv)**2,grad[:,:,None])[:,:,0]
            norm=np.sqrt(np.maximum(np.sum(grad*step,axis=1)/mu,0.))
            damping=np.where(norm<.45,1.,1./(1+norm))
            d+=damping[:,None]*step
            if norm.max()<.035:break
    W[:,idx,idx]=d
    # certify strict PSD after quantization downstream.
    eps=np.maximum(0.,-np.linalg.eigvalsh(W)[:,0]+1e-10)
    return d+eps[:,None]

def separation(n,grid,name,time_budget=1e6):
    keys,weight,pp=profiles(n,grid)
    pats=np.array(pp)
    print('separation',n,len(keys),len(pats),flush=True)
    rng=np.random.default_rng(674)
    indices=sorted(set(rng.choice(len(pats),min(90,len(pats)),replace=False))|{0,len(pats)-1})
    best=0
    start=time.monotonic()
    for step in range(30):
        v,active=solve(n,grid,indices)
        if not np.all(np.isfinite(v)) or np.max(abs(v))>10:
            print('skipping unbounded');indices=sorted(set(indices)|set(rng.choice(len(pats),150)));continue
        chunks=[diagonal(v,pats[i:i+512],end=.000015) for i in range(0,len(pats),512)]
        d=np.vstack(chunks)
        d[indices]=active
        budgets=np.sum(d,axis=1)
        obj=np.dot(v,weight)/(128*n*n)
        mass=np.pi**2*obj/budgets.max()
        print(step,'max norm',budgets.max(),'upper and lower',np.pi**2*obj,mass,'time',round(time.monotonic()-start,1),flush=True)
        if mass>best:
            np.savez(name,n=n,grid=grid,w=v,d=d)
            best=mass
        bad=[j for j in np.argsort(budgets)[::-1] if budgets[j]>1.0005 and j not in set(indices)]
        if not bad or time.monotonic()-start>time_budget:break
        indices=sorted(set(indices)|set(bad[:60]))
if __name__=='__main__':
    n=int(sys.argv[1]);g=list(map(int,sys.argv[2].split(',')))
    separation(n,g,sys.argv[3])
