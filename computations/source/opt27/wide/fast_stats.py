from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
import time,sys
P=Path(__file__).resolve().parent;B=P.parent/'bulk';ref=P.parent/'widefine';base=np.load(ref/'extend25.npz');q28=np.load(B/'fine1.npz');q56=np.load(B/'fine2.npz');nv=len(base['born']);mp=np.full(len(q28['ids']),nv);mp[base['born']]=np.arange(nv)
T=time.monotonic()
if not (P/'fast-sig.npz').exists():
  classes=np.ascontiguousarray(base['mat']);lookup={a.tobytes():j for j,a in enumerate(classes)};links=[]
  for rr,gm,mult in [(np.load(ref/'rr25.npy',mmap_mode='r'),mp,2),(q56['rr'],base['fmap'],1)]:
    ids=[]
    for start in range(0,len(rr),430):
      r=rr[start:start+430];g=gm[r];z=np.zeros((len(r),nv+1),np.uint8);np.add.at(z,(np.arange(len(r))[:,None],g),mult);ids.extend(lookup[a.tobytes()] for a in z[:,:-1])
    links.append(ids)
  np.savez(P/'fast-sig.npz',link1=links[0],link2=links[1]);print('built cache',time.monotonic()-T,flush=True)
s=np.load('extend25-seed.npz');x=s['x'];class_cost=np.zeros(len(base['mat']));ix=np.load(P/'fast-sig.npz');u=[]
for l in range(3):
 f=np.load(B/f'fine{l}.npz');n=int(f['n']);d=s[f'd{l}'];p=np.where(f['den']>0,x[f['ids']]/np.maximum(1,f['den']),0);r=f['rr'];j,k=np.triu_indices(n,1);cs=[]
 for st in range(0,len(r),400):
  a=r[st:st+400];ir=1/np.sqrt(d[st:st+len(a)]);H=np.zeros((len(a),n,n),complex);H[:,j,k]=.5j*p[a]*ir[:,j]*ir[:,k];H+=H.conj().swapaxes(1,2);cs.extend(-np.linalg.eigvalsh(H)[:,0])
 u.append(np.array(cs))
cod=base['codes2'];c28=np.r_[u[1],u[0][cod].mean(1)];np.maximum.at(class_cost,ix['link1'],c28);np.maximum.at(class_cost,ix['link2'],u[2]);A=base['mat'];obj=base['objective'];pure=np.load(ref/'frozen-pure.npz')['used'];mask=np.ones(nv,bool);mask[pure]=False;bound=.00012; subset=class_cost+A[:,mask].sum(1)*(.5*bound)>1-1e-10;print('retained classes',np.sum(subset),'of',len(A),flush=True);ret=linprog(-obj[mask],A_ub=csr_matrix(A[subset][:,mask].astype(float)*.5),b_ub=np.maximum(0,1-class_cost[subset]),bounds=(0,bound),method='highs');v=np.zeros(nv);v[mask]=ret.x;baseline=float(s['area']);print('frozen',len(pure),'add',v@obj,'bulk',baseline,'sum',baseline+v@obj,'elapsed',time.monotonic()-T,flush=True);np.savez('frozen-pure.npz',inc=v,ok=mask,used=pure,area=baseline+v@obj)
np.savez('extend25.npz',born=base['born'],fmap=base['fmap'],codes2=cod,objective=obj,inc=np.r_[v,1],cos=c28,mat=A,gg=class_cost)
