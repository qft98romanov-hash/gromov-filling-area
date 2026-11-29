import numpy as np,json,time,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'bulk';f='real'+sys.argv[1];n=14*2**int(sys.argv[1]);g=np.asarray(json.loads((base/(f+'.grid')).read_text()));m=len(g)-1;lab=np.fromfile(base/(f+'.bin'),np.uint8).reshape(-1,n);lim=4*n-8;ok=((g[lab]<lim)&(g[lab+1]>-lim)).all(1);ix=np.flatnonzero(ok);L=lab[ix];K=len(L);t=time.monotonic();B=(K+7)//8;full=(1<<K)-1
W=[]
for j in range(n):
 masks=[int.from_bytes(np.packbits(L[:,j]==s,bitorder='little').tobytes(),'little') for s in range(m)];r={}
 for lo in range(m):
  k=0
  for hi in range(lo,m): k|=masks[hi];r[(lo,hi)]=k
 W.append(r)
pos=np.arange(2*n);dist=abs(pos[:,None]-pos[None,:]-.5);dist=8*np.minimum(dist,2*n-dist);cy=np.concatenate([L,m-1-L],axis=1);lo=np.array([np.max(g[cy]-dist[:,j],axis=1) for j in range(2*n)]).T;hi=np.array([np.min(g[cy+1]+dist[:,j],axis=1) for j in range(2*n)]).T;lower=np.maximum(lo,-lim);upper=np.minimum(hi,lim);a=np.searchsorted(g,lower,side='right')-1;b=np.searchsorted(g,upper,side='left')-1;exp=a*(m+1)+b;forbidden=(((a<0)|(a>=m)|(b<0)|(b>=m)|(b<a)).any(1));lookup=[{s*(m+1)+t:v for (s,t),v in d.items()} for d in W];# possible child interior interval when 28 max≤12
core=( (lo<4*n-16)&(hi>-(4*n-16))).all(1)
# possible canonical idx0 label: compare most constraining columns first
steps=[0,n//2,n//4,3*n//4]+list(range(1,n));steps=list(dict.fromkeys(steps));perms=[(j+sg*np.arange(n))%(2*n) for j in range(2*n) for sg in (1,-1)]; tab=np.array(perms)[:,steps];W2=[lookup[j] for j in steps];nz=0;baseout=Path(__file__).with_name('graph'+str(n));np.savez(str(baseout)+'.npz',indices=ix,core=core,shape=lab.shape)
with open(str(baseout)+'.bin','wb') as of:
 for p,v in enumerate(exp):
  ret=0
  for row in v[tab].tolist():
   # stop early as most rotations have impossible first (minimum) label
   test=W2[0].get(row[0],0)
   if test:
    for rr,jj in zip(row[1:],W2[1:]):
     test&=jj.get(rr,0)
     if not test:break
    ret|=test
  nz+=ret.bit_count();of.write(ret.to_bytes(B,'little'))
  if p%2500==0:print(n,p,len(ix),nz,round(time.monotonic()-t,1),flush=True)
print('done',n,len(ix),nz,core.sum(),round(time.monotonic()-t,1),flush=True)
