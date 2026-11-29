import sys,json,time,numpy as np
from pathlib import Path
BASE=Path('../../opt26/fuse').resolve();sys.path.insert(0,str(BASE/'oriented'))
from geom import profiles,levels
from weights import geometric_weights
l,b=map(int,sys.argv[1:]);src=json.loads((BASE/'verified-primal-final'/f'optimized-L{l}.json').read_text());par=json.loads((BASE/'verified-primal-final'/f'optimized-L{l-1}.json').read_text());n=src['n'];g=src['grid'];print('start',n,b,flush=True)
w,pats,inh,new=levels(par,n,g,b);print('found',n,b,len(w),len(pats),len(new),flush=True)
x=np.array(pats,dtype='int16');np.savez(f'patterns{n}-{b}.npz',rr=x,w=w,inh=np.array([(i,-1 if j is None else j) for i,j in inh]),new=new)
