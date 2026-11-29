import sys,json,time
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'oriented'))
from geom import profiles
rng=np.random.default_rng(71129)
for level in range(3):
 src=base/'oriented'/f'joint_fixed-L{level}.json';c=json.loads(src.read_text());n=c['n'];T=c['T']
 keys,weights,pats=profiles(n,c['grid'],c.get('band'))
 pats=np.array(pats);p=np.array(c['p'])/T;d=np.array(c['d'])/T
 ii,jj=np.triu_indices(n,1);W=np.zeros((len(pats),n,n));W[:,ii,jj]=p[pats];W-=W.transpose(0,2,1)
 H=1j*W/2;H[:,np.arange(n),np.arange(n)]=d
 eig,vec=np.linalg.eigh(H)
 best=np.zeros(len(pats));bestz=np.ones((len(pats),n),complex)
 starts=[np.angle(vec[:,:,0]),np.angle(vec[:,:,1])]+[rng.uniform(0,2*np.pi,(len(pats),n)) for _ in range(5)]
 for start in starts:
  z=np.exp(1j*start)
  for sweep in range(120):
   for i in rng.permutation(n):
    h=np.einsum('bi,bi->b',W[:,i,:],z);z[:,i]=np.where(abs(h)>1e-30,-1j*h/np.maximum(abs(h),1e-30),z[:,i])
  val=np.einsum('bi,bij,bj->b',z.conj(),W,z).imag/2
  hit=val>best;best[hit]=val[hit];bestz[hit]=z[hit]
 ub=d.sum(axis=1)
 order=np.argsort(best)[-20:][::-1]
 print('LEVEL',n,'max lower',max(best),'max upper',max(ub),'maxgap',max(ub-best),flush=True)
 print([(int(j),round(float(best[j]),11),round(float(ub[j]),11),round(float(eig[j,0]),11)) for j in order],flush=True)
 np.savez(base/f'rank_scan{n}.npz',W=W,lb=best,ub=ub,z=bestz,eig=eig,d=d,pats=pats,weights=weights,p=p)
