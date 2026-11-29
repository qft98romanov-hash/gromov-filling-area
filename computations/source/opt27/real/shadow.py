import numpy as np,json,math,sys
from pathlib import Path
p=Path(__file__).resolve().parent.parent/'bulk'; rr=Path(__file__).resolve().parents[2]/'opt26'; sys.path.insert(0,str(rr/'fuse'/'oriented'));from weights import key,geometric_weights
for l in range(2):
 n=14*2**l;j,k=np.triu_indices(n,1)
 for typ in ('old','real'):
  g=np.array(json.loads((p/f'{typ}{l}.grid').read_text()));labs=np.fromfile(p/f'{typ}{l}.bin',np.uint8).reshape(-1,n);cut=-4*n+8; gone=g[labs[:,0]+1]<=cut
  print(l,typ,len(labs),gone.sum())
  if typ=='old':
   co={k:i for i,k in enumerate(sorted(geometric_weights(n,g.tolist())[0]))};m=len(g)-1;look=np.array([[[co.get(key(n,t,a,b,m),-1) for b in range(m)] for a in range(m)] for t in range(n)]);pat=look[k-j,labs[:,j],labs[:,k]];o=np.lexsort(pat.T[::-1]);dual=json.loads((rr/'report'/'upper312.json').read_text())['rows'];v=sum(w for lev,i,_,w in dual if lev==l and gone[o[i]])/1e11*math.pi**2;print('dual mass',v)
