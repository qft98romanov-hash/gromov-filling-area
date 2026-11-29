from pathlib import Path
import sys,numpy as np,time
here=Path(__file__).resolve().parent;src=here.parents[1]/'opt26';sys.path[:0]=[str(src/'rank'/'deps'),str(src/'fuse'/'search_signed')];from active import diagonal
s=np.load(here/'start.npz');x=s['x'];worst=0;out={}
for l in range(3):
 q=np.load(here/f'a{l}.npz');n=int(q['n']);rr=q['rr'];w=q['p'];d=np.vstack([diagonal(w,rr[i:i+96],start_mu=.003,end=2e-7) for i in range(0,len(rr),96)]);b=d.sum(1);worst=max(worst,b.max());out[f'd{l}']=d/b[:,None];print(l,b.max(),flush=True)
np.savez(here/'a-ready.npz',x=x/worst,**out)
