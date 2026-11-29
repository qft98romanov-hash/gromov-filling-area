import json,sys
import numpy as np
from fractions import Fraction
from pathlib import Path
b=int(sys.argv[1]);s=np.load('data112.npz' if b==1 else f'data112-band{b}.npz');w=np.load(sys.argv[2]);parent=json.loads(Path('verified-primal-final/optimized-L2.json').read_text())
P=parent['T'];Q=10**14;T=2*P*Q;shrink=1.-1e-8;ix=s['ids'];rnum=round(float(w['r'])*Q*shrink);p=[round(w['p'][j]*Q*shrink)*2*P if a< -1 else (0 if a==-1 else rnum*parent['p'][a]) for j,a in enumerate(ix)]
diags=[[int(np.floor(float(x)*Q))*2*P for x in row] for row in w['d']]
assert max(map(sum,diags))<=T
rho=Fraction(sum(int(a)*int(v) for a,v in zip(s['w'],p)),128*112**2*T)
z=dict(n=112,grid=s['grid'].tolist(),p=p,d=diags,rho=str(rho),T=T,band=b,parent='optimized-L2.json',rnum=rnum)
name=Path('verified-primal-final')/f'level112-band{b}.json';name.write_text(json.dumps(z,separators=(',',':')))
print(str(rho),float(rho)*np.pi**2,flush=True)
