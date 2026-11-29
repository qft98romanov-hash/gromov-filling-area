import json,sys,os
from fractions import Fraction
from pathlib import Path
import numpy as np
import ctypes
r=Path('../../opt26/fuse/oriented');sys.path.insert(0,str(r));from verify import witness
T=10**14; typ,proposal,dirname=sys.argv[1:];out=Path(dirname);out.mkdir(exist_ok=True);s=np.load(proposal);seed=s['x'];v=np.r_[np.rint(seed*(1-2e-8)*T/4).astype('int64')*4,0];parent=None
for l in range(3):
 q=np.load(f'{typ}{l}.npz');n=int(q['n']);rr=q['rr'];weights=q['weight'];ids=q['ids'];den=q['den'];p=np.where(den>0,v[ids]//np.maximum(den,1),0); d=np.floor(s[f'd{l}']*T).astype('int64');assert d.sum(1).max()<=T
 # order matches geom.profiles canonical sort, retain one witness for each distinct row
 cg=None
 if l==0:
  from selective_verify import mappings
  cg=json.loads(Path('real0.grid').read_text());grp,_,_=mappings(n,q['grid'].tolist(),cg,2);rr=np.array(grp,dtype='uint16')[rr]
 order=np.lexsort(rr.T[::-1]);rr=rr[order];d=d[order];keep=np.r_[True,(rr[1:]!=rr[:-1]).any(1)]; rr=rr[keep];d=d[keep];lower=Fraction(sum(int(a)*int(b) for a,b in zip(p,weights)),128*n*n*T);spec=dict(n=n,grid=q['grid'].tolist(),T=T,p=p.tolist(),d=d.tolist(),rho=str(lower));name=f'bulk-L{l}.json'
 if cg is not None:spec.update(central_grid=cg,refine_band=2)
 if parent is not None:spec.update(parent=parent,joint=True,band=2)
 (out/name).write_text(json.dumps(spec,separators=(',',':')));parent=name
 print(n,len(rr),str(lower),float(lower)*np.pi**2,flush=True)
