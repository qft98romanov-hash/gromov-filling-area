from pathlib import Path
import json,sys
from bisect import bisect_right
import numpy as np
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'opt26'/'cap'/'oriented'));from weights import key
DIRECTIONS=[(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]
class BoundaryCone:
 def __init__(self,cap,level,nv):
  data=json.loads(Path(cap).read_text());self.n=n=int(level['n']);self.nv=nv;self.a,self.b=np.triu_indices(n,1);g=level['grid'];ix=[bisect_right(g,4*n-abs(8*i-4))-1 for i in range(n)];keys={tuple(v):i for i,v in enumerate(level['keys'])};keys=np.array([keys[key(n,j-i,ix[i],ix[j],len(g)-1)] for i,j in zip(self.a,self.b)]);self.ids=level['ids'][keys];den=level['den'][keys];self.mult=np.where(den>0,1/np.maximum(1,den),0);Q=data['Q'];self.c=np.array(data['c'])/Q;S={tuple(z['path']):z['pair'] for z in data['splits']};K=[]
  for le in data['leaves']:
   k=np.diag(np.array(le['d'])/Q).astype(complex)
   for l,(ang,t) in enumerate(zip(le['path'],le['t'])):
    i,j=S[tuple(le['path'][:l])];xr,yi=DIRECTIONS[ang];k[i,j]-=t*(xr+1j*yi)/(2*Q);k[j,i]=k[i,j].conjugate()
   va,u=np.linalg.eigh(k);assert va[0]>0;K.append((u/np.sqrt(va))@u.conj().T)
  self.K=np.array(K);self.nleaf=len(K)
 def cuts(self,x):
  n=self.n;u=x[:self.nv];c=x[self.nv:];m=np.zeros((n+1,n+1),complex);m[self.a,self.b]=.5j*u[self.ids]*self.mult;m[:n,n]=-.5j*c;m+=m.conj().T.copy()
  H=self.K@m@self.K;e,V=np.linalg.eigh(H);norm=-e[:,0];idx=np.arange(len(norm));v=(self.K[idx]@V[idx,:,0,None])[:,:,0];g=(v[:,self.a].conj()*v[:,self.b]).imag;gc=-(v[:,:n].conj()*v[:,n,None]).imag;gs=np.zeros((len(idx),self.nv+1));np.add.at(gs,(idx[:,None],self.ids[None,:]+1),g*self.mult)
  cuts=np.column_stack((gs[:,1:],gc));assert np.max(abs(cuts@x-norm))<5e-8
  return max(norm),cuts[norm>.995]
