import json,sys,numpy as np,time
from pathlib import Path
BASE=Path('../../opt26/fuse').resolve();seed=sys.argv[1];nz=0;cur=np.load(f'candidate-{seed}.npz');t0=time.monotonic()
for idx,(n,b) in enumerate([(28,3),(56,2)],1):
 src=np.load(f'patterns{n}-{b}.npz') if n==28 else np.load(BASE/'data2.npz');rr=src['rr'];p=cur[f'p{idx}'];old=cur[f'd{idx}'];j,k=np.triu_indices(n,1);ii=np.arange(n);out=[];alltr=[]
 for start in range(0,len(rr),96):
  r=rr[start:start+96];m=len(r);w=p[r];H=np.zeros((m,n,n),dtype=complex);H[:,j,k]=.5j*w;H+=H.conj().transpose(0,2,1)
  d=old[start:start+96].copy();mu=0.003;d+=10*mu
  for mu in (.003,.0005,.00008,.000013,2e-6,3e-7,4e-8):
   for it in range(14):
    H[:,ii,ii]=d;V=np.linalg.inv(H);g=mu*V[:,ii,ii].real-1
    delta=np.linalg.solve(mu*abs(V)**2,g[:,:,None])[:,:,0];nn=np.sqrt(np.maximum(0,(g*delta).sum(1)/mu));d+=np.where(nn<.4,1,1/(1+nn))[:,None]*delta
    if np.max(nn)<.025:break
  H[:,ii,ii]=d;val=np.linalg.eigvalsh(H)[:,0];d+=np.maximum(2e-12-val,0)[:,None];total=d.sum(1);alltr.extend(total);out.extend(d/total[:,None]);
  if start%960==0:print(n,start,np.max(total),'time',round(time.monotonic()-t0,1),flush=True)
 out=np.array(out);print('DONE',n, np.quantile(alltr,[0,.5,.75,.9,.99,1]),flush=True);np.save(f'dopt{n}-{seed}.npy',out)
