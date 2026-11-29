import numpy as np,sys,itertools,time,json
from pathlib import Path
R=Path(__file__).resolve().parent;S=R.parent/'bulk';seed=np.load(sys.argv[1]);x=seed['x'];t=time.monotonic();out={}
for l,n in enumerate((14,28)):
 d=np.load(S/f'real{l}.npz');dg=seed[f'd{l}'];rr=d['rr'];p=np.r_[x,0][d['ids']]/np.maximum(d['den'],1);p[d['den']==0]=0;j,k=np.triu_indices(n,1);U=[]
 for i in range(0,len(rr),300):
  row=rr[i:i+300];inv=1/np.sqrt(dg[i:i+300]);H=np.zeros((len(row),n,n),complex);H[:,j,k]=.5j*p[row]*inv[:,j]*inv[:,k];H+=H.conj().swapaxes(1,2);U.extend(-np.linalg.eigvalsh(H)[:,0]);
 U=np.array(U);v=np.load(R/f'graph{n}.npz');idx=v['indices'];core=v['core'];K=len(idx);W=np.memmap(R/f'graph{n}.bin','u1',mode='r',shape=(K,(K+7)//8));weight=U[idx];left=(1<<K)-1;neighbor=np.zeros(K)
 for i in np.argsort(weight)[::-1]:
  mask=int.from_bytes(W[i],'little')&left;left^=mask
  while mask:
   e=mask&(-mask);mask^=e;neighbor[e.bit_length()-1]=weight[i]
  if left==0:break
 if n==28:neighbor[core]=np.maximum(neighbor[core],1.)
 assert np.all(neighbor>0)
 budget=np.full(len(U),1.02);bb=np.ones(K);deny=0;win=[]
 # Only grant slack to an independent set with a demonstrably underused neighbor budget.
 for si in np.argsort(weight)[::-1]:
  if weight[si]<.993:break
  if n==28 and core[si]:continue
  sm=1<<int(si)
  if sm&deny:continue
  adj=int.from_bytes(W[si],'little')
  if adj&sm:continue
  extra=min(.003,max(0.,.7*(1-neighbor[si])))
  if extra<.000015:continue
  bb[si]=1+extra;win.append((si,extra,adj));deny|=adj
 for si,extra,adj in win:
  while adj:
   e=adj&(-adj);adj^=e;j=e.bit_length()-1;bb[j]=min(bb[j],1-extra)
 print('new independent vertices',len(win),'number lowered',sum(bb<1),flush=True)
 # Symmetric clipping around 1 preserves b_s+b_t<=2; floor into rational units
 budget[idx]=bb;bi=np.floor(budget*1e8).astype('int64');out[f'b{l}']=bi;print(n,'norm raw',U.max(),'budget weighted',(U/(bi*1e-8)).max(),'above',sum(bb>1+1e-6),'critical high advantage',sum((bb>1.0001)&(weight>.998)),'time',round(time.monotonic()-t,1),flush=True)
 order=np.argsort(bi[idx])[::-1];left=(1<<K)-1;neighbor=np.zeros(K,dtype='int64')
 for i in order:
  mask=int.from_bytes(W[i],'little')&left;left^=mask
  while mask:
   e=mask&(-mask);mask^=e;neighbor[e.bit_length()-1]=bi[idx[i]]
  if left==0:break
 assert np.all(bi[idx]+neighbor<=2*10**8)
 if n==28:assert np.all(bi[idx[core]]<=10**8)
np.savez(sys.argv[2],**out)
