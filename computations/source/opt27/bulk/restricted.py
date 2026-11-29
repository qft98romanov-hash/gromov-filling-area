"""Fast targeted adjustment of newly refined grid coefficients at levels 28 and 56."""
import sys,numpy as np,json,time
from pathlib import Path
from types import SimpleNamespace
from scipy.sparse import csr_matrix
from scipy.optimize._highspy._core import _Highs
st=time.monotonic();typ='real';source,tag=sys.argv[1:3]; mode=sys.argv[3] if len(sys.argv)>3 else 'new';ip=np.load(source);seed=ip['x'];nv=len(seed);s=np.r_[seed,0];D=[]
for i in range(3):
 q=SimpleNamespace(**dict(np.load(f'{typ}{i}.npz'))); q.n=int(q.n);q.M=len(q.rr);q.j,q.k=np.triu_indices(q.n,1);q.d=ip[f'd{i}'];q.id=q.ids[q.rr].astype('int16');q.id[q.id<0]=nv;q.fx=np.where(q.den[q.rr]>0, .5/(np.maximum(1,q.den[q.rr])*np.sqrt(q.d[:,q.j]*q.d[:,q.k])),0.);q.use=np.arange(q.M);D.append(q)
O=np.bincount(D[-1].ids+1,D[-1].weight/np.maximum(D[-1].den,1),minlength=nv+1)[1:]*np.pi**2/(128*56**2);select=np.arange(346,nv)
if mode=='new':
 sys.path.insert(0,'../../opt26/fuse/oriented');from weights import key
 dup=[]
 for i in [1,2]:
  q=D[i];a=np.load(f'full{i}.npz');g=a['grid'];h=q.grid;n=q.n;sub=np.searchsorted(g,(h[:-1]+h[1:])*.5)-1;cp=np.where(q.den==1)[0];mapping=[key(n,k,sub[u],sub[v],len(g)-1) for k,u,v in q.keys[cp]];from collections import Counter
  count=Counter(mapping);dup.extend(int(q.ids[j]) for j,m in zip(cp,mapping) if count[m]>1)
 select=np.array(sorted(dup))
idx=np.arange(len(select),dtype=np.int32);K=len(select);co=np.full(nv+1,K,dtype=int);co[select]=idx
for q in D:
 q.im=co[q.id].astype('int16');q.r0=(s[q.id]*q.fx).astype(float)
S=np.zeros(K);lp=_Highs()
for k,v in [('threads',1),('log_to_console',False),('presolve','off'),('dual_feasibility_tolerance',1e-8),('primal_feasibility_tolerance',1e-9)]:lp.setOptionValue(k,v)
lim=.00025;lp.addVars(K,S-lim,S+lim);lp.changeColsCost(K,idx,-O[select]);print('dim',K,'seed',O@seed,flush=True)
def calc(q,x,ix,vec=False):
 h=np.zeros((len(ix),q.n,q.n),dtype=complex);h[:,q.j,q.k]=1j*(q.r0[ix]+q.fx[ix]*x[q.im[ix]]);h+=h.conj().swapaxes(1,2)
 if vec:
  v,V=np.linalg.eigh(h);return -v[:,0],V[:,:,0]
 return -np.linalg.eigvalsh(h)[:,0]
def cut(q,x,ids):
 v,u=calc(q,x,ids,True);edge=(u[:,q.j].conj()*u[:,q.k]).imag*2*q.fx[ids];rows=np.zeros((len(ids),K+1));np.add.at(rows,(np.arange(len(ids))[:,None],q.im[ids]),edge);A=csr_matrix(rows[:,:-1]);N=len(ids);rhs=1-v+A@x[:-1];lp.addRows(N,np.full(N,-np.inf),rhs,A.nnz,A.indptr,A.indices,A.data)
xc=np.zeros(K);bestval=0.;candidate=xc.copy();localbest=0;tent=xc.copy();bestnorm=1.; base0=0;selvals=np.arange(D[0].M)
for j in range(0,len(selvals),500):base0=max(base0,calc(D[0],np.r_[xc,0],selvals[j:j+500]).max())
for it in range(155):
 full=it%9==0;xc=tent.copy() if full and it else xc;x=np.r_[xc,0];worst=base0;obj=O@seed+O[select]@xc
 for q in D[1:]:
  ix=np.arange(q.M) if full else q.use;n=np.concatenate([calc(q,x,ix[j:j+400]) for j in range(0,len(ix),400)]);worst=max(worst,n.max());
  if full:q.use=np.unique(np.r_[ix[n>.9993],ix[np.argsort(n)[-90:]]]);
  iv=np.flatnonzero(n>(.9980 if it==0 else 1+3e-9));ct=(700 if it==0 else 230)
  if len(iv)>ct:order=np.argsort(n[iv]);iv=iv[np.r_[order[-ct//2:],order[:-ct//2:max(1,(len(order)-ct//2)//(ct//2))]]]
  for j in range(0,len(iv),300):cut(q,x,ix[iv[j:j+300]])
 if full:
  if obj/worst>bestval:
   bestval=obj/worst;candidate=xc.copy();bestnorm=worst;xp=seed.copy();xp[select]+=xc;np.savez(tag+'-best.npz',area=bestval,x=xp/worst,**{f'd{l}':q.d for l,q in enumerate(D)})
  localbest=bestval;tent=candidate.copy()
 elif obj/worst>localbest:localbest=obj/worst;tent=xc.copy()
 if it%2==0:print(it,round(obj,8),round(worst,6),round(bestval,9),round(time.monotonic()-st,1),flush=True)
 if it and it%18==0:lim=min(lim*1.4,.002);lp.changeColsBounds(K,idx,candidate-lim,candidate+lim)
 lp.run();sol=np.asarray(lp.getSolution().col_value);t=.25 if it%6==3 else .65 if it%5==0 else .95;xc=candidate+t*(sol-candidate)
