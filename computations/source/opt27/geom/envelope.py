from pathlib import Path
import numpy as np,sys,json,math
root=Path(__file__).resolve().parents[2]/'opt26'/'report';sys.path.insert(0,str(root/'oriented'))
from boxes import profiles as boxes
from geom import profiles
rr=np.arange(0,1.281,.002);maxi=[]
for level in range(3):
 z=json.loads((root/f'optimized-L{level}.json').read_text()); n=z['n'];g=np.array(z['grid']); band=z.get('band');k,w,pats=profiles(n,list(g.astype(int).tolist()),band);_,_,labels=boxes(n,list(g.astype(int).tolist()),band);W=np.array(z['p'])/z['T'];D=np.array(z['d'])/z['T'];
 norm=[];drange=[];phi=np.arange(112)*2*np.pi/112;directions=np.cos(np.arange(n)[:,None]*np.pi/n-phi)*2/n
 lo=[];hi=[];types=[]
 for i,(pp,labellist) in enumerate(zip(pats,labels)):
  M=np.zeros((n,n));M[np.triu_indices(n,1)]=W[list(pp)];M=M-M.T;d=D[i];scaling=np.outer(1/np.sqrt(d),1/np.sqrt(d));norm.append(np.linalg.eigvalsh(1j*M*scaling/2)[-1]*sum(d))
  for ll in labellist:
   l=g[np.array(ll)]*np.pi/(8*n);h=g[np.array(ll)+1]*np.pi/(8*n)
   # Tighten cyclic Lipschitz envelope for all coordinates independently; save Fourier box projection upper bounds.
   cyc=np.arange(2*n);dmat=np.minimum(cyc,2*n-cyc)*np.pi/n
   upper=np.r_[h,-l];lower=np.r_[l,-h];up=np.array([(upper+np.roll(dmat,j)).min() for j in range(n)]);down=np.array([(lower-np.roll(dmat,j)).max() for j in range(n)]);mid=(up+down)/2;rad=(up-down)/2
   cu=mid@directions+rad@np.abs(directions);lrad=max(0,-cu.min());hrad=cu.max()/np.cos(np.pi/112)
   # Z of full continuum has quadrature error at most pi/(2n) plus harmonics constant for linear interpolation.
   triang=np.sinc(.5/n)**2;err=np.pi/(2*n) # piecewise linear approx, ∫ 0..h bound h²/4
   lo.append(max(0,lrad*triang-err));hi.append(hrad*triang+err);types.append(i)
 norm=np.array(norm);types=np.array(types);lo=np.array(lo);hi=np.array(hi);op=np.array([np.max(np.r_[0,norm[types[(lo<=r)&(r<=hi)]]]) for r in rr]);maxi.append(op)
 print('level',n, 'nboxes',len(lo),'norms',np.quantile(norm,[0,.5,.9,.99,1]), 'shell',np.round(op[::50],8),flush=True)
 np.savez(Path(__file__).with_name(f'levels{n}.npz'),low=lo,high=hi,types=types,norm=norm)
upper=np.max(maxi,axis=0);print('integrated',np.trapezoid((1-upper[rr<=4/np.pi])*2*np.pi*rr[rr<=4/np.pi],rr[rr<=4/np.pi]));
