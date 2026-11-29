"""Marginal area sensitivity to global bulk weights, from a locally optimal cap barrier."""
from pathlib import Path
from bisect import bisect_right
import sys,json,numpy as np
from scipy.linalg import cho_factor,cho_solve
from verify_double import get_boundary,DIRECTIONS
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'opt26'/'cap'/'oriented'));from weights import key
src,branch,out=sys.argv[1:4];base,ee=get_boundary(src);n=base['n'];T=base['T'];g=base['grid'];d=json.loads(Path(branch).read_text());Q=d['Q'];c=np.array(d['c'])/Q;S=np.r_[-1.,np.ones(n-1)];M=n+1;ij=np.triu_indices(n,1);w=np.zeros((M,M));w[ij]=np.array(ee)/T;w[:n,n]=-c;w=w-w.T;sp={tuple(s['path']):s['pair'] for s in d['splits']};Z=np.zeros((M,M),complex)
for l in d['leaves']:
 H=.5j*w;dd=np.array(l['d'])/Q;H[np.arange(M),np.arange(M)]=dd
 for k,(j,t) in enumerate(zip(l['path'],l['t'])):
  a,b=sp[tuple(l['path'][:k])];v0,v1=DIRECTIONS[j];H[a,b]-=t/Q*(v0+1j*v1)/2;H[b,a]=H[a,b].conj()
 Z+=cho_solve(cho_factor(H),np.eye(M))
dc=-Z[n,:n].imag;mu=dc@S/(dc@dc);print('estimated mu',mu,'stationarity',np.linalg.norm(mu*dc-S)/np.sqrt(n))
dw=mu*Z[ij].imag;f=np.load(root/'opt27'/'bulk'/'fine2.npz');keys={tuple(k):i for i,k in enumerate(f['keys'])};ix=np.array([bisect_right(g,4*n-abs(8*i-4))-1 for i in range(n)]);ids=np.array([keys[key(n,j-i,ix[i],ix[j],len(g)-1)] for i,j in zip(*ij)]);pk=f['ids'][ids];dn=f['den'][ids];co=np.bincount(pk+1,np.where(dn, dw/np.maximum(dn,1),0),minlength=748)[1:]*np.pi**2/(2*n);bulk=np.bincount(f['ids']+1,f['weight']/np.maximum(f['den'],1),minlength=748)[1:]*np.pi**2/(128*n*n)
np.save(out,co);print('norms',np.linalg.norm(co),np.linalg.norm(bulk),'stress point',mu*dc@S)
