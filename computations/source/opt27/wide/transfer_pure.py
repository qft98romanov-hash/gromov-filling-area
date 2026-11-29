"""Freeze the 23 inherited ring coefficients visible in the angular midpoint cap cell."""
from pathlib import Path
import numpy as np,sys
from scipy.sparse import hstack,csr_matrix
from scipy.optimize import linprog
sys.path.insert(0,'../../opt26/fuse/oriented');from weights import key
f=np.load('../bulk/fine2.npz');g=f['grid'];n=56;l=np.searchsorted(g,4*n-abs(8*np.arange(n)-4),side='right')-1;ix={tuple(k):i for i,k in enumerate(f['keys'])};j,k=np.triu_indices(n,1);rows=[ix[key(n,b-a,l[a],l[b],len(g)-1)] for a,b in zip(j,k)];z=np.load('extend25.npz');s=np.load('extend25-seed.npz');rg=np.arange(len(z['born']));used=np.unique(z['fmap'][rows]);used=used[used<len(rg)];ok=~np.isin(rg,used);obj=z['objective'];area=float(s['area']);A=csr_matrix(z['mat'][:,ok].astype(float)*.5);base=z['gg'];gain=linprog(-obj[ok],A_ub=A,b_ub=np.maximum(0,1.-base),bounds=(0,None),method='highs');v=np.zeros(len(rg));v[ok]=gain.x;cost=max(1.,np.max(base+A@v[ok]));val=(area+obj@v)/cost;print('frozen',len(used),'gain',val-area,'score',val,'norm',cost,flush=True)
np.savez('frozen-pure.npz',inc=v,area=val,cost=cost,used=used,ok=ok)
