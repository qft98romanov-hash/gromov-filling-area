import json,numpy as np,time,sys,itertools
from pathlib import Path
P=Path(__file__).resolve().parent.parent/'bulk';S=Path(__file__).resolve().parent;n=14;m=len(np.load(P/'real0.npz')['grid'])-1;g=np.load(P/'real0.npz')['grid'];L=np.fromfile(P/'real0.bin','u1').reshape(-1,n);cost=np.load(S/'graph28cost.npz')['u0'];K=int(sys.argv[1]);idx=np.argsort(cost)[::-1][:K];grid=np.arange(2*n);ii=grid[:,None]-grid[None,:];ds=[2*np.minimum(abs(4*ii-r),8*n-abs(4*ii-r)) for r in range(4)];perms=[(q+s*np.arange(2*n))%(2*n) for s in (1,-1) for q in range(2*n)];res=[]
for i in idx:
 l=L[i];cy=np.r_[l,m-1-l];lo=g[cy[perms]] if False else g[cy[np.array(perms)]];hi=g[1+cy[np.array(perms)]];cases=[]
 for r in (1,2,3):
  left=np.max(lo[:,:,None]-ds[r][None,:,:],axis=1);right=np.min(hi[:,:,None]+ds[r][None,:,:],axis=1);cases.append(np.all((hi[None,:,:]>left[:,None,:])&(lo[None,:,:]<right[:,None,:]),axis=2))
 C1,C2,C3=cases;ok=False
 for j in np.flatnonzero(C1[0]):
  inn=np.flatnonzero(C2[0]&C1[j]);end=C3[0]&C2[j];
  for k in inn:
   ee=np.flatnonzero(end&C1[k]);
   if len(ee):ok=True;break
  if ok:break
 res.append(ok)
print('fourfold',K,sum(res),'first',list(zip(idx[:20],res[:20])));np.savez(S/'fourfold.npz',indices=idx,possible=np.array(res))
