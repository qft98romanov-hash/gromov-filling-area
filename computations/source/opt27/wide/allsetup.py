from pathlib import Path
import json,numpy as np,sys,bisect
BASE=Path('../../opt26/fuse').resolve();S=Path(sys.argv[1]).resolve();sys.path.insert(0,str(BASE/'oriented'));dst=Path(sys.argv[2]);dst.mkdir(exist_ok=True)
from geom import profiles,levels
from weights import geometric_weights,key
nv=0
for l,b in enumerate([None,3,2]):
 orig=json.loads((S/f'optimized-L{l}.json').read_text());n=orig['n'];g=orig['grid'];p=np.array(orig['p'])/orig['T'];
 if l==0:w=profiles(n,g)[1];new=np.arange(len(w));inh=np.empty((0,2),int)
 else:
  w,pt,inh,new=levels(par,n,g,b);inh=np.array([(j,-1 if k is None else k) for j,k in inh]);
 if l!=1: rr=np.load(BASE/f'data{l}.npz')['rr'];dg=np.array(orig['d'])/orig['T']
 else:
  rr=np.load('patterns28-3.npz')['rr'];exec(Path('prep.py').read_text().split('l,b=map')[0].replace("BASE=Path('../../opt26/fuse').resolve();",''));args=Path('prep.py').read_text().split('l,b=map')[1].split('sys.argv[1:]);')[1].split('np.savez')[0].replace("S=BASE/'verified-primal-final';",'');savevals=locals().copy();loc=locals().copy();loc['b']=3;exec(args,loc,loc);dg=loc['dia'];
 ix=np.full(len(w),-1);den=np.zeros(len(w),int);ix[new]=np.arange(len(new))+nv;den[new]=1;nv+=len(new)
 if l:
  j,k=inh.T;q=k>=0;ix[j[q]]=lastix[k[q]];den[j[q]]=lastdn[k[q]]*2
 dg=dg/dg.sum(1)[:,None];np.savez(dst/f'data{l}.npz',ids=ix,den=den,n=n,rr=rr,weight=w,original=p,diag=dg)
 lastix=ix;lastdn=den;par=orig
print(nv)
