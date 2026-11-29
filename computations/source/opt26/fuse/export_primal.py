import json
from pathlib import Path
from fractions import Fraction
import numpy as np
from sys import argv

root=Path(__file__).resolve().parent
outdir=Path(argv[2])
outdir.mkdir(exist_ok=True,parents=True)
T=10**14
with np.load(argv[1]) as z:
    x=z['x']
    v=np.r_[np.round((1-2e-7)*x*T/4).astype('int64')*4,0]
    for i in range(3):
        src=json.loads((root/'oriented'/f'joint_fixed-L{i}.json').read_text())
        table=np.load(root/f'data{i}.npz')
        den=table['den']
        p=np.where(den>0,v[table['ids']%313]//np.maximum(1,den),0)
        d=np.floor(z[f'd{i}']*T).astype('int64')
        assert (d.sum(1)<=T).all()
        rho=Fraction(sum(int(a)*int(b) for a,b in zip(p,table['weight'])),128*src['n']**2*T)
        src.update(T=T,p=p.tolist(),d=d.tolist(),rho=str(rho))
        if i:src['parent']=f'optimized-L{i-1}.json'
        (outdir/f'optimized-L{i}.json').write_text(json.dumps(src,separators=(',',':')))
        print('level',i,rho,'x pi^2 =',float(rho)*np.pi**2)
