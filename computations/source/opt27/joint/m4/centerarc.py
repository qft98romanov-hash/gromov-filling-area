"""Polish radius estimates for full-grid primal candidates on their complete active sets."""
from pathlib import Path
import numpy as np,sys,time
r=Path(__file__).resolve().parents[1];src=(r/'highspace.py').read_text();sys.argv.append('poly');exec(src[:src.index('for ff in list')].replace('nv=684','nv=747').replace("f'real{lev}.npz'","f'fine{lev}.npz'").replace('here=Path(__file__).resolve().parent','here=Path(__file__).resolve().parents[1]')); s=(r/'faster.py').read_text();exec(s[s.index('def matrix(d,w):'):s.index('sys.path.insert(0,str(root.parent')]);second=np.load(sys.argv[3])['x'];first=np.load(sys.argv[1])['x'];best=0
baseu=np.load(sys.argv[1]);baset=np.load(sys.argv[3]);
for t in (.48,.73,.26,.62,.38):
 x=first+t*(second-first);M=[];w0=np.r_[x,0];stocks=[]
 for d in ds:
  d.dn=(1-t)*baseu[f'd{d.level}']+t*baset[f'd{d.level}'];d.dn/=d.dn.sum(1)[:,None]
  z=d.rs;p=w0[d.ids]*d.mult;q=zeros=np.zeros(len(z));
  for ix in np.array_split(z,1+len(z)//300):q[ix]=fixednorm(matrix(d,p[d.rr[ix]]),d.dg,d.dn[ix])
  head=q.max();target=min(.9991,head-.0006);ii=np.where(q>target)[0];print(t,'level',d.level,'head',head,'candidates',len(ii),flush=True)
  # Descending score, terminate once all remaining initial scores lie below the achieved maximum.
  inds=ii[np.argsort(q[ii])[::-1]];bestscore=-np.inf
  for ix in np.array_split(inds,max(1,1+len(inds)//80)):
   if not len(ix) or q[ix[0]]<=bestscore:break
   dd,_=opt_block(d,matrix(d,p[d.rr[ix]]),d.dn[ix]*q[ix,None]);q2=dd.sum(1);good=q2<q[ix];d.dn[ix[good]]=dd[good]/q2[good,None];q[ix[good]]=q2[good];bestscore=max(bestscore,q[ix].max())
  M.append(q.max());stocks.append(d.dn)
 area=obj@x/max(M);print('full',t,area,M,flush=True)
 if area>best:
  best=area;np.savez(r/'m4'/'central-best.npz',x=x/max(M),area=best,**{f'd{d.level}':d.dn for d in ds})
