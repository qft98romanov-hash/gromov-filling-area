import json,sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
r=Path(__file__).resolve().parent; s=np.load(r/'data112.npz'); w=np.load(sys.argv[1]); parentpath=Path((r/'parent-path.txt').read_text());parent=json.loads(parentpath.read_text()); P=parent['T'];Q=10**14;T=2*P*Q;factor=1.-1e-8;ix=s['ids'];rnum=round(float(w['r'])*Q*factor);p=[round(w['p'][j]*Q*factor)*2*P if a< -1 else (0 if a==-1 else rnum*parent['p'][a]) for j,a in enumerate(ix)];d=[[int(np.floor(v*Q))*2*P for v in line] for line in w['d']];assert max(map(sum,d))<=T;rho=F(sum(int(u)*int(v) for u,v in zip(s['w'],p)),128*112**2*T);z=dict(n=112,grid=s['grid'].tolist(),p=p,d=d,rho=str(rho),T=T,band=1,parent=parentpath.name,rnum=rnum);pp=Path(sys.argv[2]);pp.write_text(json.dumps(z,separators=(',',':')));print(rho, float(rho)*np.pi**2,flush=True)
