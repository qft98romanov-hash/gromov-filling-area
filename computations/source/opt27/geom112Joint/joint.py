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
start=time.monotonic();zeros=np.zeros(N);op=clarabel.DefaultSettings();op.verbose=False;op.max_threads=1
rvs={56:rng.choice(len(rr),2200,False),112:rng.choice(len(labs),680,False)};active={};orig={}
for lev,ids in rvs.items():
 v,_=evaluate(lev,zeros,ids,False);active[lev]=ids[np.argsort(v)[-100:]];orig[lev]=dict(zip(ids,v))
print('variables',nf,N-nf,'base',base,flush=True);y=zeros.copy();cen=y.copy();br=0.;cuts=[];rhs=[]
for t in range(42):
 wor=0;tmin=1
 for lev in (56,112):
  sel=active[lev];val,A=evaluate(lev,y,sel);oi=np.array([orig[lev][i] for i in sel]);e=val>1;wor=max(wor,val.max());tmin=max(0,min(tmin,np.min((1-oi[e])/(val[e]-oi[e])) if np.any(e) else 1.))
  cuts.extend(A);rhs.extend(1-val+A@y)
  if t%5==4: active[lev]=np.unique(np.r_[sel[np.argsort(val)[-65:]],rng.choice(rvs[lev],40,False)])
 score=tmin*obj@y
 if score>br: br=score;cen=tmin*y;np.savez(wd/'best.npz',x=cen,area=base+br)
 A=sparse.csc_matrix(np.stack(cuts));rhs=np.array(rhs);pen=np.r_[np.full(nf,590.),np.full(N-nf,180.)];sv=clarabel.DefaultSolver(sparse.diags(pen,format='csc'),-obj-pen*cen,A,rhs,[clarabel.NonnegativeConeT(len(rhs))],op);sol=sv.solve();v=np.array(sol.x);y=cen+.46*(v-cen)
 if t%6==4:
  keep=(np.array(sol.z)>1e-9)|(rhs-A@v<.00003);cuts=list(A[keep].toarray());rhs=list(rhs[keep])
 else:rhs=list(rhs)
 print(t,'sample-only',base+br,'parent gain',obj[:nf]@cen[:nf],'child gain',obj[nf:]@cen[nf:],'raw',base+obj@y,'worst',wor,'sec',round(time.monotonic()-start,1),flush=True)
