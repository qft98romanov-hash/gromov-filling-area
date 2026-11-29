import json,numpy as np,sys,time
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'bulk';typ=sys.argv[1];l=int(sys.argv[2]);tag=f'{typ}{l}';grid=np.array(json.loads((base/(tag+'.grid')).read_text()));n=14*2**l;labs=np.fromfile(base/(tag+'.bin'),dtype='u1').reshape(-1,n);m=len(grid)-1
# child of size 2n tested in two-unit endpoint band; limit on parent ticks = 4n-8
limit=4*n-8; inside=(np.max(grid[labs],axis=1)<limit)&(np.min(grid[labs+1],axis=1)>-limit);idx=np.flatnonzero(inside);li=labs[idx];
# Feasibility of interleaving self with a dihedral copy. Interleaving: even i, odd i at half-step, old (ticks) distance 8* min(abs(i-j-.5), 2n-abs(i-j-.5)); same parity already OK.
def test(s0):
 L=li[s0];sz=len(L); cyc=np.concatenate([L,m-1-L],axis=1);lo=grid[cyc];hi=grid[cyc+1];pos=np.arange(2*n);dist=abs(pos[:,None]-pos[None,:]-.5);dist=8*np.minimum(dist,2*n-dist);Tlo=np.max(lo[:,:,None]-dist[None,:,:],axis=1);Thi=np.min(hi[:,:,None]+dist[None,:,:],axis=1);lo0=Tlo[:,:n];hi0=Thi[:,:n];mask=np.zeros(sz,bool);first=np.full(sz,-1)
 for sign in (1,-1):
  for r in range(2*n):
   perm=(r+sign*np.arange(n))%(2*n);A=lo[:,perm];B=hi[:,perm];good=((B>lo0)&(A<hi0)).all(1);first[good&~mask]=r if sign==1 else (2*n+r);mask|=good
 return mask,first
res=[];div=[]
for b in np.array_split(np.arange(len(li)),max(1,len(li)//1000)):
 ans,fi=test(b);res.extend(ans);div.extend(fi)
res=np.array(res);print(typ,'n=',n,'total',len(labs),'inherited-interior',len(idx),'self pair',sum(res),'not self pair',sum(~res),flush=True);np.savez(Path(__file__).with_name(f'selfpair-{tag}.npz'),interior=idx,failed=idx[~res],subpos=np.asarray(div))
