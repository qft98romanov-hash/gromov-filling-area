"""Attach explicit trace savings at two levels without altering angular weights."""
from pathlib import Path
from fractions import Fraction
import sys,shutil,json,math
import numpy as np
w=Path(__file__).resolve().parent;src=w/'high/deeper';out=w/'high/deeperReserve';out.mkdir(exist_ok=True);f=np.load(w/'high/extrap-best.npz');T=10**14;margins=[Fraction(64,10**6),Fraction(58,10**6)]
for i,s in enumerate(margins):
 p=json.loads((src/f'bulk-L{i}.json').read_text());s0=np.load(w.parent/f'bulk/real{i}.npz'); sig=s0['rr'];di=f[f'd{i}'];order=np.lexsort(sig.T[::-1]);sig=sig[order];keep=np.r_[True,np.any(sig[1:]!=sig[:-1],axis=1)];di=di[order][keep];di=np.floor(di*(1.-float(s))*T).astype('int64');assert di.sum(1).max()<=int(T*(1-s));p['d']=di.tolist();(out/f'bulk-L{i}.json').write_text(json.dumps(p,separators=(',',':')))
for nm in ['bulk-L2.json','sector36.json']:shutil.copyfile(src/nm,out/nm)
sys.path.insert(0,str(w.parents[1]/'opt26/cap'));from verify_branch import verify
_,_,rho=verify(out/'bulk-L2.json',out/'sector36.json');s,t=margins;q=t*Fraction(25,29)**2+(s-t)*Fraction(11,15)**2;enh=rho/(1-q);print(rho,q,enh,float(enh)*math.pi**2,flush=True)
