from pathlib import Path
import json,math,sys
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'opt26/fuse/oriented'));from weights import geometric_weights,key
for path in [R/'opt26/fuse/verified-primal-final/optimized-L0.json',R/'opt27/wide/wideoracle/optimized-L0.json']:
 z=json.loads(path.read_text());g=z['grid'];n=z['n'];core=(len(g)-2)//2;keys={k:i for i,k in enumerate(sorted(geometric_weights(n,g)[0]))};p=np.array([z['p'][keys[key(n,k,core,core,len(g)-1)]]/z['T'] for k in range(1,n)]);j=np.arange(1,n);ms=np.array([1,3,5]);ks=np.array([9,11,13]);s=np.sin(np.pi*ms[:,None]*j/n)@((n-j)*p);V=np.sin(np.pi*ms[:,None]*ks/28);beta=np.linalg.solve(V.T,np.ones(3));print('source',path,'S',s,'multipliers',beta,'increments',np.abs(beta)*(1-np.abs(s))*16*math.pi**2/196,'sum',np.sum(np.abs(beta)*(1-np.abs(s)))*16*np.pi**2/196,flush=True)
 # V augmented rational geometry upper via bounding all 7 wavelengths.
