from pathlib import Path
import sys,json,numpy as np
from itertools import combinations
from collections import deque
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;root=here.parents[1]/'opt26'/'fuse';sys.path.insert(0,str(root.parent/'cap'));from conditional import certify_numerically
from verify_branch import positive,DIRECTIONS
O=here/'sector_hybrid';O.mkdir(exist_ok=True);src=np.load(here/'temp_phase.npz');x=src['x']*(1-2e-7);U=json.loads((here/'unresolved.json').read_text());fs=[np.load(root/f'data{lev}.npz') for lev in range(3)];T=10**14;Q=10**12;u=np.r_[np.round(x*T/4).astype(np.int64)*4,0]; matrices={}
for lev,ix,_,_ in U:
 f=fs[lev];n=int(f['n']);p=np.where(f['den']>0,u[f['ids']%313]//np.maximum(1,f['den']),0);a,b=np.triu_indices(n,1);I=np.zeros((n,n),dtype=np.int64);I[a,b]=p[f['rr'][ix]];I-=I.T.copy();matrices[lev,ix]=I

def cert(lev,ix,path,pairs):
 I=matrices[lev,ix];n=len(I);B=I/T;cells=[(*ij,t) for ij,t in zip(pairs,path)];val,vec,G=certify_numerically(B,cells,max_mu=1e-8,stop=.9999988)
 if val<.9999995:
  d=np.ceil((vec[:n]+3e-11)*Q).astype('int64').tolist();tau=np.maximum(0,np.rint(vec[n:]*Q)).astype('int64').tolist();budget=1000*sum(d);re=[[0]*n for i in range(n)];im=[[int(I[i,j])*Q for j in range(n)] for i in range(n)];
  for i in range(n):re[i][i]=2*T*d[i]
  for (i,j,ang),mult in zip(cells,tau):
   a,b=DIRECTIONS[ang];re[i][j]-=mult*T*a;im[i][j]-=mult*T*b;budget-=mult*(1306 if a and b else 923)
  assert budget<=1000*Q;positive(re,im)
  return 'leaf',d,tau
 diag=np.maximum(G.diagonal().real,1e-10);corr=abs(G)/np.sqrt(diag[:,None]*diag[None,:]);d=np.maximum(vec[:n],1e-12);cut=set(pairs);opts=[(d[i]*d[j]/(d[i]+d[j])*(1-min(corr[i,j],1))**2,i,j) for i,j in combinations(range(n),2) if (i,j) not in cut];return 'split',*max(opts)[1:]

def solve(cell):
 lev,ix,_,initial=cell;fn=O/f'{lev}-{ix}.json';remaining=deque([((),())]);leaves=[];splits=[];maxnodes=480
 while remaining:
  path,ps=remaining.popleft();ans=cert(lev,ix,path,ps)
  if ans[0]=='leaf':leaves.append(dict(path=path,d=ans[1],t=ans[2]));continue
  if len(path)>=4 or len(remaining)+len(leaves)+len(splits)>maxnodes:return lev,ix,'unresolved',len(leaves),len(remaining)
  pair=(int(ans[1]),int(ans[2]));splits.append(dict(path=path,pair=pair));remaining.extend((path+(k,),ps+(pair,)) for k in range(8))
 fn.write_text(json.dumps(dict(Q=Q,level=lev,index=ix,leaves=leaves,splits=splits),separators=(',',':')));return lev,ix,'success',len(leaves),0
if __name__=='__main__':
 import multiprocessing
 with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context('fork')) as ex:
  for ans in ex.map(solve,U):print(ans,flush=True)
