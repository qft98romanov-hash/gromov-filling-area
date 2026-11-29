"""First variation of the boundary action under odd scalar transport, in the physical coordinate X."""
from pathlib import Path
import sys,json
import numpy as np
src=Path(__file__).resolve().parents[1]/'release'/'oriented';sys.path.insert(0,str(src))
from weights import geometric_weights,key
spec=json.loads(Path(sys.argv[1]).read_text());n=spec['n'];g=np.array(spec['grid'])/8;w={k:p/spec['T'] for k,p in zip(sorted(geometric_weights(n,spec['grid'])[0]),spec['p'])}
N=len(g)-1
grad=np.zeros(len(g))
for k in range(1,n):
 for i in range(1,N):
  x=g[i]; lo=max(x-k,-x-(n-k));hi=min(x+k,-x+(n-k))
  length=np.maximum(0,np.minimum(hi,g[1:])-np.maximum(lo,g[:-1]))
  diff=[w.get(key(n,k,i-1,t,N),0)-w.get(key(n,k,i,t,N),0) for t in range(N)]
  grad[i]+=2*(n-k)*np.dot(length,diff)*np.pi**2/n**2
net=(grad-grad[::-1])[len(g)//2+1:-1]
print('derivatives moving all thresholds beyond j outward together:',str(np.round(np.cumsum(net[::-1])[::-1],7)),flush=True)
