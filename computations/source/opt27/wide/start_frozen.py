"""Set up the geometrically widened field at an exact base, keeping cap entries fixed."""
from pathlib import Path
import os,sys,shutil,subprocess,json
from fractions import Fraction
import numpy as np
P=Path(__file__).resolve().parent;root=P.parent;tag=sys.argv[1];dest=root/('wideJ'+tag);dest.mkdir(exist_ok=True)
src=root/'wideJB'
for name in ['prep25.py','inner25.py','export25.py','check_ring_cap.py']:shutil.copyfile(src/name,dest/name)
if not (dest/'rr25.npy').exists():os.link(root/'widefine/rr25.npy',dest/'rr25.npy')
ref=root/'joint/m4';s=np.load(ref/f'snapshot-{tag}.npz');x=s['x'].copy()
for l in range(3):
 f=np.load(root/f'bulk/fine{l}.npz');doc=json.loads((ref/f'cert{tag}/bulk-L{l}.json').read_text());p=np.array(doc['p'])/doc['T'];a=f['den']==1;x[f['ids'][a]]=p[a]
np.savez(dest/'extend25-seed.npz',x=x,area=float(Fraction(doc['rho']))*np.pi**2,**{f'd{l}':s[f'd{l}'] for l in range(3)})
os.chdir(dest)
cmds=[['prep25.py','extend25-seed.npz'],[str(P/'fast_stats.py')]];names=['prep25.log','extend25.log'];jobs=[subprocess.Popen([sys.executable,*args],stdout=open(log,'w'),stderr=subprocess.STDOUT) for args,log in zip(cmds,names)];assert all(p.wait()==0 for p in jobs)
subprocess.run([sys.executable,'inner25.py'],stdout=open('inner25.log','w'),stderr=subprocess.STDOUT,check=True)
