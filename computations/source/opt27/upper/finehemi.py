from pathlib import Path
from types import SimpleNamespace
import numpy as np
from hemisphere import samples
p=Path(__file__).resolve().parent;b=p.parent/'bulk';D=[]
for l,n in enumerate((14,28,56)):
 s=np.load(b/f'fine{l}.npz');d=SimpleNamespace(l=l,n=n,grid=s['grid'],labels=np.fromfile(b/f'fine{l}.bin','uint8').reshape(-1,n));D.append(d)
i,z=samples(D[0],D,p);np.savez(p/'finehemi0.npz',i=i,z=z)
