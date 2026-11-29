import sys,json,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'release'
sys.path.insert(0,str(p));from verify_branch import get_boundary,geometric_weights
z,ed=get_boundary(sys.argv[1]);n=z['n'];g=np.array(z['grid'])/8;K=geometric_weights(n,z['grid'])[0];N=len(g)-1;wave=[0]*(n//2);wc=np.zeros(n//2);sg=np.ones(n);sg[0]=-1;W=np.zeros((n,n));W[np.triu_indices(n,1)]=np.asarray(ed)/z['T'];W-=W.T.copy();v=W@sg
# Distance bands j and its negative in the boundary row, indexed according to geometric grid bins.
bb=np.searchsorted(g,n/2-np.abs(np.arange(n)-.5),side='right')-1
col=np.minimum(bb,N-1-bb)
for (k,u,t),pv in zip(sorted(K),z['p']):
 for h in (u,t):
  wc[min(h,N-1-h)] += pv/z['T']*K[k,u,t]*np.pi**2/(128*n*n)
for s in range(n//2):
 gain=np.sum(abs(v[col==s]))*np.pi**2/(2*n)
 print(s,round(wc[s],5),round(gain,5),round(gain-wc[s],5))
