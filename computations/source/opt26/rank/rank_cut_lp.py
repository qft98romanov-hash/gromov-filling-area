import sys,json,time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'oriented'))
from geom import profiles,levels
cs=[json.loads((base/'oriented'/f'joint_fixed-L{k}.json').read_text()) for k in range(3)]
maps=[];cnt=0
for k,c in enumerate(cs):
 if k==0:
  m=[(j,1.) for j in range(len(c['p']))];cnt=len(m)
 else:
  _,_,inh,new=levels(cs[k-1],c['n'],c['grid'],c['band']);m=[None]*len(c['p'])
  for j in new:m[j]=(cnt,1.);cnt+=1
  for j,old in inh:
   if old is None:m[j]=(0,0.)
   else: idx,fact=maps[-1][old];m[j]=(idx,fact/2)
 maps.append(m)
rows=[];seed=[]
for k,c in enumerate(cs):
 n=c['n'];a=np.load(base/f'rank_scan{n}.npz');pat=a['pats'];z=a['z'];ii,jj=np.triu_indices(n,1)
 idx=np.array([p[0] for p in maps[k]]);factor=np.array([p[1] for p in maps[k]])
 co=np.imag(z[:,ii].conj()*z[:,jj]);mat=np.zeros((len(pat),cnt))
 for j in range(len(pat)): np.add.at(mat[j],idx[pat[j]],co[j]*factor[pat[j]])
 rows.append(sparse.csr_matrix(mat));seed.append((pat,ii,jj,idx,factor))
weights=profiles(cs[-1]['n'],cs[-1]['grid'],cs[-1].get('band'))[1]
obj=np.zeros(cnt)
for w,(idx,factor) in zip(weights,maps[-1]):obj[idx]+=w*factor/(128*cs[-1]['n']**2)
A=sparse.vstack(rows,format='csr')
t=time.monotonic()
r=linprog(-obj,A_ub=A,b_ub=np.ones(A.shape[0]),bounds=[(-1,1)]*cnt,method='highs')
print('vars',cnt,'rows',A.shape[0],r.message,'area upper numerical',-r.fun*np.pi**2,'seconds',time.monotonic()-t,flush=True)
np.savez(base/'rankcut_lp.npz',x=r.x,obj=obj,dual=-r.ineqlin.marginals,lowerdual=r.lower.marginals,upperdual=-r.upper.marginals)
rng=np.random.default_rng(29)
for iteration in range(15):
 maxnorm=0.;newrows=[]
 for k,c in enumerate(cs):
  n=c['n'];pat,ii,jj,idx,factor=seed[k];p=r.x[idx]*factor
  W=np.zeros((len(pat),n,n));W[:,ii,jj]=p[pat];W-=W.transpose(0,2,1)
  _,eigvec=np.linalg.eigh(1j*W)
  best=np.full(len(pat),-np.inf);bz=np.ones((len(pat),n),complex)
  for theta in [np.angle(eigvec[:,:,0]),rng.uniform(0,2*np.pi,(len(pat),n)),rng.uniform(0,2*np.pi,(len(pat),n))]:
   z=np.exp(1j*theta)
   for sweep in range(70):
    for i in rng.permutation(n):
     h=np.einsum('bi,bi->b',W[:,i,:],z);z[:,i]=np.where(abs(h)>1e-30,-1j*h/np.maximum(abs(h),1e-30),z[:,i])
   val=np.einsum('bi,bij,bj->b',z.conj(),W,z).imag/2
   hit=val>best;best[hit]=val[hit];bz[hit]=z[hit]
  maxnorm=max(maxnorm,best.max());viol=np.flatnonzero(best>1.0000001)
  co=np.imag(bz[viol][:,ii].conj()*bz[viol][:,jj]);mat=np.zeros((len(viol),cnt))
  for j,patternj in enumerate(viol):np.add.at(mat[j],idx[pat[patternj]],co[j]*factor[pat[patternj]])
  newrows.append(sparse.csr_matrix(mat))
  print('iter',iteration,'n',n,'viol',len(viol),'max',best.max(),flush=True)
 A=sparse.vstack([A]+newrows,format='csr')
 candidate=float(np.dot(obj,r.x))*np.pi**2/maxnorm
 oldx=r.x.copy();r=linprog(-obj,A_ub=A,b_ub=np.ones(A.shape[0]),bounds=[(-1,1)]*cnt,method='highs')
 print('ITER',iteration,'upper',-r.fun*np.pi**2,'heuristic feasible',candidate,'maxnorm',maxnorm,'rows',A.shape[0],'seconds',time.monotonic()-t,flush=True)
 np.savez(base/'rankcut_lp_iter.npz',x=r.x,previous=oldx,obj=obj,maxnorm=maxnorm,upper=-r.fun*np.pi**2,candidate=candidate)
