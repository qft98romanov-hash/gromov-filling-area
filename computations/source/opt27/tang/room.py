import json,sys
from pathlib import Path
import numpy as np
from verify_double import get_boundary
from conditional import certify_numerically
base,edges=get_boundary(sys.argv[1]);src=json.loads(Path(sys.argv[2]).read_text());n=base['n'];T=base['T'];Q=src['Q'];W=np.zeros((n,n));W[np.triu_indices(n,1)]=np.asarray(edges)/T;W-=W.T.copy();splits={tuple(x['path']):x['pair'] for x in src['splits']};src['c']=[0]*n
for l in src['leaves']:
 path=tuple(l['path']);cs=[(*splits[path[:k]],j) for k,j in enumerate(path)];val,v,gr=certify_numerically(W,cs,max_mu=3e-9,stop=-1);gap=1-val
 assert gap>0
 d=np.r_[v[:n]+.38*gap/n,.61*gap];l['d']=np.ceil(d*Q).astype('int64').tolist();l['t']=np.rint(v[n:]*Q).astype('int64').tolist()
 print(path,val,flush=True)
Path(sys.argv[3]).write_text(json.dumps(src,separators=(',',':')))
