from pathlib import Path
import sys
p=Path(__file__).with_name('stress_oblique.py').read_text();exec(p[:p.index('for i in ids:')])
from scipy.optimize import milp,LinearConstraint,Bounds
q=.8;r=3;lam=-.00003760512497581758;L=(Y[(ig+r)%(2*n)]-Y[(ig+n+1-r)%(2*n)])*.5
vbits=np.r_[np.zeros(n),np.ones(2*n)];I=np.eye(n);O=np.zeros((n,n));e=1e-6
C=np.vstack([np.c_[G,O,O],np.c_[G,O,-(1-q+e)*I],np.c_[-G,-(1-q+e)*I,O],np.c_[G,(1+q+e)*I,O],np.c_[-G,O,(1+q+e)*I],np.c_[O,I,I]])
lower=np.r_[np.full(n,-1+e),np.full(5*n,-np.inf)];upper=np.r_[np.full(n,1-e),np.full(2*n,q-e),np.ones(3*n)];constraint=LinearConstraint(C,lower,upper);SOL=[];worst=(-1,None)
for k,i in enumerate(ids[:60]):
 a=labs[i];iv=1/np.sqrt(d[i]);H=np.zeros((n,n),complex);H[ii,jj]=.5j*pweights[rr[i]] if False else .5j*np.where(f['den']>0,seed['x'][f['ids']]/np.maximum(1,f['den']),0)[rr[i]];H+=H.conj().T;H*=iv[:,None]*iv[None,:];eigs,vec=np.linalg.eigh(H);v=vec[:,0];zv=v*iv;co=-np.array([np.real(vv.conj().T@(0.5j*(np.outer(a,b)-np.outer(b,a)))@vv) for a,b,vv in zip(G,L,[zv]*n)])
 bounds=Bounds(np.r_[g[a]+e,np.zeros(2*n)],np.r_[g[a+1]-e,np.ones(2*n)]);ret=milp(np.r_[np.zeros(n),-co,-co],integrality=vbits,bounds=bounds,constraints=constraint,options={'time_limit':2})
 if not ret.success:continue
 vv=ret.x[:n];bit=(abs(G@vv)<q);ae=bit-q;z=np.einsum('i,ij,ik->jk',ae,G,L);D=.5j*(z-z.T)*iv[:,None]*iv[None,:];value=-np.linalg.eigvalsh(H+lam*D)[0];grad=float(co@ae);SOL.append(dict(k=k,ix=int(i),grad=grad,old=float(-eigs[0]),new=float(value),v=vv.tolist(),cat=bit.tolist()));print(k,i,round(-eigs[0],11),round(value,11),round(grad,7),flush=True)
 if value>worst[0]:worst=(value,int(i))
print('adversary worst',worst);(P/'oblique-adversary.json').write_text(json.dumps(SOL,indent=2)+'\n')
