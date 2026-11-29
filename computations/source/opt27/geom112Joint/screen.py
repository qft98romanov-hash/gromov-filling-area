"""Joint sample of level-56 and level-112 coefficient updates with inherited diagonals."""
from pathlib import Path
from types import SimpleNamespace
import json,sys,time,numpy as np
from scipy import sparse
wd=Path(__file__).resolve().parent;root=wd.parent;deps=wd.parents[1]/'opt26';sys.path[:0]=[str(deps/'rank'/'deps'),str(deps/'fuse'/'oriented')];import clarabel
from weights import key,geometric_weights
s=np.load(root/'geom112Q'/'band2.npz');h=np.load(root/'bulk'/'real2.npz');parent=json.loads((root/'bulk'/'certQ1'/'bulk-L2.json').read_text());g=s['grid'];qg=h['grid'];w=s['w'];look=s['look'];labs=s['labs'];d=s['diag'];p0=s['p'];af=s['free'];j,k=np.triu_indices(112,1);rr=h['rr'];a,b=np.triu_indices(56,1);rng=np.random.default_rng(394257);rng2=np.random.default_rng(91);hf=np.where(h['den']==1)[0];nf=len(hf);N=nf+len(af);par=np.array(parent['p'])/parent['T'];assert len(np.unique(hf))==nf
ip={tuple(v):i for i,v in enumerate(h['keys'])};keys=sorted(geometric_weights(112,g.tolist())[0]);sub=np.searchsorted(4*qg,g[1:]+g[:-1])-1;idx=np.array([ip[key(56,k//2,sub[u],sub[v],len(qg)-1)] if k%2==0 else len(par) for k,u,v in keys]);hp=np.full(len(par)+1,N);hp[hf]=np.arange(nf);child1=hp[idx];child2=np.full(len(keys),N);child2[af]=nf+np.arange(len(af));wp=h['weight'][hf]*np.pi**2/(128*56**2);wc=w[af]*np.pi**2/(128*112**2);obj=np.r_[wp,wc];base=w@p0*np.pi**2/(128*112**2);D=np.empty((len(rr),56));order=np.lexsort(rr.T[::-1]);D[order]=np.array(parent['d'])/parent['T'];D/=D.sum(1)[:,None]
def evaluate(lvl,y,rows,vectors=True):
 Y=np.r_[y,0];vals=[];As=[]
 for I in np.array_split(rows,1+len(rows)//44):
  if lvl==56:
   J,K=a,b;gids=rr[I];s1=hp[gids];wg=par[gids]+Y[s1];sq=1/np.sqrt(D[I])
  else:
   J,K=j,k;z=labs[I];gids=look[k-j,z[:,j],z[:,k]];s1=child1[gids];s2=child2[gids];wg=p0[gids]+.5*Y[s1]+Y[s2];sq=1/np.sqrt(d[I])
  H=np.zeros((len(I),lvl,lvl),complex);H[:,J,K]=.5j*wg*sq[:,J]*sq[:,K];H+=H.conj().swapaxes(1,2)
  if not vectors: vals.extend(-np.linalg.eigvalsh(H)[:,0]);continue
  val,V=np.linalg.eigh(H);u=V[:,:,0]*sq;e=(u[:,J].conj()*u[:,K]).imag;out=np.zeros((len(I),N+1));np.add.at(out,(np.arange(len(I))[:,None],s1),e if lvl==56 else e*.5)
  if lvl==112: np.add.at(out,(np.arange(len(I))[:,None],s2),e)
  vals.extend(-val[:,0]);As.extend(out[:,:N])
 return np.array(vals),np.array(As)

start=time.monotonic();ss=np.load(wd/'best.npz');x=ss['x'];score=float(ss['area']);print('testing preliminary',score,'on all global cells',flush=True)
for lev,t in [(56,len(rr)),(112,len(labs))]:
 ids=np.arange(t);nw=0
 for i in range(0,t,900):
  v,_=evaluate(lev,x,ids[i:i+900],False);nw=max(nw,max(v));print(lev,min(i+900,t),nw,round(time.monotonic()-start,1),flush=True)
 print('global norm this level',lev,nw,flush=True)
