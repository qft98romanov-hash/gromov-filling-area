import sys,json,bisect,time
import numpy as np
from pathlib import Path
from itertools import combinations
wd=Path(__file__).resolve().parent; base=wd.parents[1]/'opt26'/'fuse'/'oriented';sys.path.insert(0,str(base));from weights import geometric_weights,key
parentpath=Path(sys.argv[1]).resolve(); parent=json.loads(parentpath.read_text());n=112;pn=56;b=1;g=json.loads((wd/'grid1.json').read_text());pg=parent['grid'];K,W=geometric_weights(n,g);keys=sorted(K);weights=np.array([K[k] for k in keys]); pkeys={k:i for i,k in enumerate(sorted(geometric_weights(pn,pg)[0]))}; gm=[bisect.bisect_right([4*v for v in pg],a+c)-1 for a,c in zip(g,g[1:])];m=len(g)-1;codes={k:i for i,k in enumerate(keys)}
lookup=np.array([[[codes.get(key(n,sep,a,b,m),-1) for b in range(m)] for a in range(m)] for sep in range(n)],dtype='int32');labs=np.fromfile(wd/'raw1.bin',dtype='uint8').reshape(-1,n);j,k=np.triu_indices(n,1);rr0=lookup[k-j,labs[:,j],labs[:,k]];rr=np.unique(rr0,axis=0);assert (rr>=0).all() and len(rr)==56
ix=np.array([pkeys[key(pn,sep//2,gm[u],gm[v],len(pg)-1)] if sep%2==0 else -1 for sep,u,v in keys]);cut=4*n-8*b
free=np.array([j for j,(_,u,v) in enumerate(keys) if min(g[u],g[v]) < -cut or max(g[u+1],g[v+1])>cut]);ids=ix.copy();ids[free]=-2-np.arange(len(free));p0=np.r_[np.array(parent['p'])/(2*parent['T']),0][ix]
np.save(wd/'inherit-112.npy',ix);np.savez(wd/'data112.npz',w=weights,rr=rr,grid=g,ids=ids,free=free);np.savez(wd/'prepared112-1.npz',p=p0,diag=np.full((len(rr),n),1./n));(wd/'parent-path.txt').write_text(str(parentpath));print('patterns free count core starting value',len(rr),len(free),weights@p0*np.pi**2/(128*n*n),flush=True)

oldg=json.loads((wd.parent/'real112'/'grid1.json').read_text()); okeys=sorted(geometric_weights(n,oldg)[0]);oind={x:i for i,x in enumerate(okeys)};cg=[bisect.bisect_right(oldg,(a+b)/2)-1 for a,b in zip(g,g[1:])]; smap=np.array([oind[key(n,k,cg[u],cg[v],len(oldg)-1)] for k,u,v in keys]); np.save(wd/'coarse-map.npy',smap)
