import numpy as np,sys,json,time
from collections import defaultdict
from pathlib import Path
from scipy.sparse import csr_matrix,vstack,hstack
from scipy.optimize import linprog
from itertools import combinations
from bisect import bisect_right
D=Path(__file__).resolve().parent;P=D.parent/'bulk';R=D.parents[1]/'opt26/fuse/oriented';sys.path.insert(0,str(R));from weights import key,geometric_weights
seed=np.load(sys.argv[1]);x=seed['x'];t=time.monotonic();DS=[np.load(P/f'fine{i}.npz') for i in range(3)];constraints={};cost=[]; obj=None
for l,f in enumerate(DS):
 n=int(f['n']);p=np.r_[x,0][f['ids']]/np.maximum(f['den'],1);p[f['den']==0]=0;di=seed[f'd{l}'];rr=f['rr'];j,k=np.triu_indices(n,1);res=[]
 for st in range(0,len(rr),240):
  q=rr[st:st+240];inv=1/np.sqrt(di[st:st+240]);H=np.zeros((len(q),n,n),complex);H[:,j,k]=.5j*p[q]*inv[:,j]*inv[:,k];H+=H.conj().swapaxes(1,2);res.extend(-np.linalg.eigvalsh(H)[:,0]);
 cost.append(np.array(res))
 if l==2:obj=p@f['weight']*(np.pi**2/(128*n*n))
# Direct pair penalty B, with integer scale 2 so that inheritance is integral.
g0=DS[0]['grid'];g=DS[1]['grid'];g2=DS[2]['grid'];n=28;keys=DS[1]['keys'];m=len(g)-1;M0=len(g0)-1;ovs=4*n;born=[]
for i,(k,u,v) in enumerate(keys):
 if min(g[u],g[v]) < -96 or max(g[u+1],g[v+1])>96:continue
 if min(g[u],g[v]) < -92 or max(g[u+1],g[v+1])>92:born.append(i)
nv=len(born);map1=np.full(len(keys),nv);map1[born]=np.arange(nv);lookup=np.full((n,m,m),nv,int);code={tuple(k):i for i,k in enumerate(keys)}
for k in range(1,n):
 for u in range(m):
  for v in range(m):lookup[k,u,v]=map1[code.get(key(n,k,u,v,m),len(keys)-1)] if key(n,k,u,v,m) in code else nv
K2=DS[2]['keys'];m2=len(g2)-1;mp=(np.searchsorted(g, .25*(g2[1:]+g2[:-1]),side='right')-1);fmap=np.full(len(K2),nv);b2=2
for i,(k,u,v) in enumerate(K2):
 if k%2 or min(g2[u],g2[v])< -208 or max(g2[u+1],g2[v+1])>208:continue
 old=code[key(n,k//2,mp[u],mp[v],m)];fmap[i]=map1[old]
objective=np.bincount(fmap,weights=DS[2]['weight'],minlength=nv+1)[:-1]*(np.pi**2/(256*56**2));print('new coeffs',nv,'action',sum(objective),obj,'maxbase',list(map(max,cost)),'elapsed',time.monotonic()-t,flush=True)

def insert(C,U):
 for c,u in zip(C,U):
  ky=c.tobytes();last=constraints.get(ky,0.);constraints[ky]=max(last,u)

rr=DS[2]['rr'];
for st in range(0,len(rr),1000):
 b=fmap[rr[st:st+1000]];C=np.zeros((len(b),nv+1),dtype='uint8');np.add.at(C,(np.arange(len(b))[:,None],b),1);insert(C[:,:-1],cost[2][st:st+1000])
labs14=np.fromfile(P/'fine0.bin','u1').reshape(-1,14);labels=np.fromfile(P/'larger1.bin','u1').reshape(-1,28);labels=labels[labels[:,0]<5];numold=len(cost[1]);
raw={r.tobytes():i for i,r in enumerate(labs14)};perms=[]
for sh in range(28):
 for sg in (1,-1):
  ix=(sh+sg*np.arange(14))%28;perms.append((ix%14,ix>=14))
parcell=np.searchsorted(g0,.25*(g[1:]+g[:-1]),side='right')-1
j,k=np.triu_indices(28,1);nb=0;costx=np.empty(len(labels));codes2=np.empty((len(labels)-numold,2),np.int32)
for st in range(0,len(labels),2000):
 lab=labels[st:st+2000];b=lookup[k-j,lab[:,j],lab[:,k]];C=np.zeros((len(b),nv+1),dtype='uint8');np.add.at(C,(np.arange(len(b))[:,None],b),2);e1=st+len(lab);evals=np.zeros(len(lab));
 if st<numold:evals[:min(e1,numold)-st]=cost[1][st:e1]
 if e1>numold:
  beg=max(st,numold)-st; to=lab[beg:];bound=0
  for parity in (0,1):
   L=parcell[to[:,parity::2]].astype('u1'); lex=np.full_like(L,M0);rg=np.arange(len(L));
   for perm,flip in perms:
    z=np.where(flip,M0-1-L[:,perm],L[:,perm]);jpos=np.argmax(z!=lex,axis=1);use=z[rg,jpos]<lex[rg,jpos];lex[use]=z[use]
   ii=np.fromiter((raw[r.tobytes()] for r in lex),np.int32);codes2[max(st,numold)-numold:e1-numold,parity]=ii;bound+=.5*cost[0][ii]
  evals[beg:]=bound
 insert(C[:,:-1],evals);costx[st:e1]=evals
 if st%20000==0:print('enumerated',st,'unique count signatures',len(constraints),'elapsed',round(time.monotonic()-t,1),flush=True)
mat=np.array([np.frombuffer(i,'uint8') for i in constraints]);gg=np.array(list(constraints.values()));A=hstack([csr_matrix(mat.astype(float)*.5),csr_matrix(gg[:,None])],format='csr');u=np.r_[objective,obj];ret=linprog(-u,A_ub=A,b_ub=np.ones(len(gg)),bounds=[(0,None)]*nv+[(0,1/max(cost[0]))],method='highs');print(ret.message,'area',-ret.fun,'base scale',ret.x[-1],'gain',-ret.fun-obj,'max newcoeff',max(ret.x[:-1]),flush=True);np.savez(D/'extend25.npz',born=born,fmap=fmap,codes2=codes2,objective=objective,inc=ret.x,cos=costx,mat=mat,gg=gg)
