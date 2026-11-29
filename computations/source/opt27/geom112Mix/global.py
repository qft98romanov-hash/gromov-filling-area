"""Joint sample of level-56 and level-112 coefficient updates with inherited diagonals."""
from pathlib import Path
from types import SimpleNamespace
import json,sys,time,numpy as np
from scipy import sparse
wd=Path(__file__).resolve().parent;root=wd.parent;deps=wd.parents[1]/'opt26';sys.path[:0]=[str(deps/'rank'/'deps'),str(deps/'fuse'/'oriented')];import clarabel
from weights import key,geometric_weights
s=np.load(wd/'band2.npz');h=np.load(root/'bulk'/'real2.npz');parent=json.loads((root/'bulk'/'certM4'/'bulk-L2.json').read_text());g=s['grid'];qg=h['grid'];w=s['w'];look=s['look'];labs=s['labs'];d=s['diag'];p0=s['p'];af=s['free'];j,k=np.triu_indices(112,1);rr=h['rr'];j56,k56=np.triu_indices(56,1);rng=np.random.default_rng(394257);rng2=np.random.default_rng(91);hf=np.where(h['den']==1)[0];nf=len(hf);N=nf+len(af);par=np.array(parent['p'])/parent['T'];assert len(np.unique(hf))==nf
ip={tuple(v):i for i,v in enumerate(h['keys'])};keys=sorted(geometric_weights(112,g.tolist())[0]);sub=np.searchsorted(4*qg,g[1:]+g[:-1])-1;idx=np.array([ip[key(56,k//2,sub[u],sub[v],len(qg)-1)] if k%2==0 else len(par) for k,u,v in keys]);hp=np.full(len(par)+1,N);hp[hf]=np.arange(nf);child1=hp[idx];child2=np.full(len(keys),N);child2[af]=nf+np.arange(len(af));wp=h['weight'][hf]*np.pi**2/(128*56**2);wc=w[af]*np.pi**2/(128*112**2);obj=np.r_[wp,wc];base=w@p0*np.pi**2/(128*112**2);D=np.empty((len(rr),56));order=np.lexsort(rr.T[::-1]);D[order]=np.array(parent['d'])/parent['T'];D/=D.sum(1)[:,None]
def evaluate(lvl,y,rows,vectors=True):
 Y=np.r_[y,0];vals=[];As=[]
 for I in np.array_split(rows,1+len(rows)//44):
  if lvl==56:
   J,K=j56,k56;gids=rr[I];s1=hp[gids];wg=par[gids]+Y[s1];sq=1/np.sqrt(D[I])
  else:
   J,K=j,k;z=labs[I];gids=look[k-j,z[:,j],z[:,k]];s1=child1[gids];s2=child2[gids];wg=p0[gids]+.5*Y[s1]+Y[s2];sq=1/np.sqrt(d[I])
  H=np.zeros((len(I),lvl,lvl),complex);H[:,J,K]=.5j*wg*sq[:,J]*sq[:,K];H+=H.conj().swapaxes(1,2)
  if not vectors: vals.extend(-np.linalg.eigvalsh(H)[:,0]);continue
  val,V=np.linalg.eigh(H);u=V[:,:,0]*sq;e=(u[:,J].conj()*u[:,K]).imag;out=np.zeros((len(I),N+1));np.add.at(out,(np.arange(len(I))[:,None],s1),e if lvl==56 else e*.5)
  if lvl==112: np.add.at(out,(np.arange(len(I))[:,None],s2),e)
  vals.extend(-val[:,0]);As.extend(out[:,:N])
 return np.array(vals),np.array(As)

start=time.monotonic();zero=np.zeros(N);center=zero.copy();best=0;opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;typ=[56,112];T={56:len(rr),112:len(labs)};orig={};aset={};cuts=[];rhs=[];bestscale=0.
old=np.load(root/'geom112Joint'/'best.npz')['x'];x=old.copy()
for lev in typ:
 ids=np.arange(T[lev]);cache=wd/f'base-{lev}.npy';v=np.load(cache) if cache.exists() else evaluate(lev,zero,ids,False)[0];np.save(cache,v);orig[lev]=v;print('seed',lev,'max',v.max(),'min',v.min(),round(time.monotonic()-start),flush=True)
for it in range(38):
 entire=it in (0,8,22,37);am=1;mx=0.
 for lev in typ:
  if entire:
   ids=np.arange(T[lev]);v,_=evaluate(lev,x,ids,False);mx=max(mx,v.max());oldids=aset.get(lev,np.array([],dtype=int));aset[lev]=np.unique(np.r_[oldids,ids[np.argsort(v)[-200:]],ids[np.argsort((v-orig[lev])/(1.00000001-orig[lev]))[-170:]]])
   b=v>1;am=min(am,np.min((1-orig[lev][b])/(v[b]-orig[lev][b])) if b.any() else 1.)
  ids=aset[lev];v,A=evaluate(lev,x,ids);b=v>1;am=min(am,np.min((1-orig[lev][ids[b]])/(v[b]-orig[lev][ids[b]])) if b.any() else 1.);mx=max(mx,v.max());order=np.argsort(v)[-130:];cuts.extend(A[order]);rhs.extend((1-v+A@x)[order])
 cand=am*x;value=obj@cand
 if entire:
  achievable=(base+obj@x)/max(1,mx)
  if achievable>bestscale:
   bestscale=achievable;np.savez(wd/'global-rescale.npz',x=x/max(1,mx),r=1/max(1,mx),area=achievable)
  print('all-screen global rescale best',bestscale, 'raw',base+obj@x,'current norm',mx,flush=True)

 if value>best and entire:
  best=value;center=cand;np.savez(wd/'verified-float.npz',x=cand,area=base+best)
 mat=sparse.csc_matrix(np.stack(cuts));b=np.array(rhs);pen=np.r_[np.full(nf,550.),np.full(N-nf,250.)];sv=clarabel.DefaultSolver(sparse.diags(pen,format='csc'),-obj-pen*center,mat,b,[clarabel.NonnegativeConeT(len(b))],opt);sol=sv.solve();vec=np.array(sol.x);x=center+.6*(vec-center)
 if it%5==3:
  keep=(np.array(sol.z)>1e-9)|(b-mat@vec<.000005);cuts=list(mat[keep].toarray());rhs=list(b[keep])
 print(it,entire,'all-scan-float-best',base+best,'mix',base+value,'raw',base+obj@x,'norm',mx,'sec',round(time.monotonic()-start,1),flush=True)
