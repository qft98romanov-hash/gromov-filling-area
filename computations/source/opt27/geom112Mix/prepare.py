import numpy as np,json,sys,time
from pathlib import Path
from bisect import bisect_right
wd=Path(__file__).resolve().parent;root=wd.parent;old=wd.parents[1]/'opt26'/'fuse'/'oriented';sys.path.insert(0,str(old));from weights import key,geometric_weights
p=json.loads((root/'bulk'/'certM4'/'bulk-L2.json').read_text());gp=p['grid'];n=112;pn=56;g=json.loads((root/'real112'/'grid2.json').read_text());m=len(g)-1;mold=len(gp)-1;wg=geometric_weights(n,g)[0];keys=sorted(wg);parentk=sorted(geometric_weights(pn,gp)[0]);pc={v:i for i,v in enumerate(parentk)};co={v:i for i,v in enumerate(keys)};sub=np.searchsorted(4*np.array(gp),np.array(g[1:])+g[:-1])-1;ip=np.array([pc[key(pn,k//2,sub[u],sub[v],mold)] if k%2==0 else -1 for k,u,v in keys]);free=np.array([i for i,(_,u,v) in enumerate(keys) if min(g[u],g[v])< -4*n+16 or max(g[u+1],g[v+1])>4*n-16]);ia=ip.copy();ia[free]=-2-np.arange(len(free));p0=np.r_[np.array(p['p'])/(2*p['T']),0][ip];weights=np.array([wg[k] for k in keys]);lookup=np.array([[[co.get(key(n,k,i,j,m),-1) for j in range(m)] for i in range(m)] for k in range(n)],dtype=np.int16);alts=np.fromfile(root/'real112'/'raw2.bin','u1').reshape(-1,n);N=len(alts);rawp=np.fromfile(root/'bulk'/'real2.bin','u1').reshape(-1,pn);ppat=np.load(root/'bulk'/'real2.npz')['rr'];order=np.lexsort(ppat.T[::-1]);del ppat;D=np.empty((len(rawp),pn));D[order]=np.array(p['d'])/p['T'];D/=D.sum(1)[:,None];labels={v.tobytes():i for i,v in enumerate(rawp)}
perm=[]
for start in range(pn*2):
 for step in [-1,1]:
  idx=(start+step*np.arange(pn))%(2*pn);perm.append((idx%pn,idx>=pn))
# Derived old certificate diagonals for both cosets. Never materialize all 112-dimensional matrices.
all_diag=np.empty((N,n));ii,kk=np.triu_indices(n,1)
pindex=np.empty((N,2),int)
for parity in (0,1):
 for i in range(0,N,256):
  orig=alts[i:i+256,parity::2];L=sub[orig];A=np.full_like(L,mold);bestp=np.empty_like(L);vec=np.arange(len(L));
  for ix,flip in perm:
   v=np.where(flip,mold-1-L[:,ix],L[:,ix]);q=np.argmax(v!=A,axis=1);chosen= v[vec,q]<A[vec,q];A[chosen]=v[chosen];bestp[chosen]=ix
  inds=[labels[r.astype('u1').tobytes()] for r in A];pindex[i:i+len(L),parity]=inds;dd=all_diag[i:i+len(L),parity::2];dd[vec[:,None],bestp]=.5*D[inds]
# On a direct sum the optimal allocation of trace between parity blocks
# is proportional to their actual certified normalized spectral norms.
A=np.load(root/'bulk'/'real2.npz')['rr']; par=np.array(p['p'])/p['T']; j,k=np.triu_indices(pn,1);norm=np.empty(len(A))
for start in range(0,len(A),300):
 end=min(start+300,len(A));ds=D[start:end];sq=1/np.sqrt(ds);H=np.zeros((end-start,pn,pn),complex);H[:,j,k]=.5j*par[A[start:end]]*sq[:,j]*sq[:,k];H+=H.conj().swapaxes(1,2);norm[start:end]=-np.linalg.eigvalsh(H)[:,0]
cm=norm[pindex];base112=cm.mean(1);print('55/112 budget',cm.max(1).min(),cm.max(1).max(),base112.min(),base112.max(),'max reserve benefit',(cm.max(1)-base112).max(),flush=True)
for parity in range(2):all_diag[:,parity::2]*=(cm[:,parity]/base112)[:,None]
np.save(wd/'base-56.npy',norm);np.save(wd/'base-112.npy',base112)
# Save labels+lookup; can regenerate each selected 112 pattern lazily.
np.savez(wd/'band2.npz',grid=g,w=weights,p=p0,ids=ia,free=free,diag=all_diag,labs=alts,look=lookup);print(N,len(free),'base',weights@p0*np.pi**2/(128*n*n),flush=True)
