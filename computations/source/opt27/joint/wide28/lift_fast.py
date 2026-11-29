from pathlib import Path
import numpy as np,sys,time
w=Path(__file__).resolve().parent;b=w.parents[1]/'bulk';tag='20_28';src=np.load(sys.argv[1]);x=src['x'][np.load(w/'source_indices.npy')];D={};n=14;coarse=np.load(b/'fine0.npz')['grid'];fine=np.load(w/'twenty0.npz')['grid'];maps=(np.searchsorted(coarse,(fine[:-1]+fine[1:])/2)-1).astype('uint8');labels=maps[np.fromfile(w/f'g{tag}-0.bin',np.uint8).reshape(-1,n)];par=np.load(w/f'{tag}parents0.npy');permfile=w/'perm.npy';old=np.fromfile(b/'fine0.bin',np.uint8).reshape(-1,n)[par];
if not permfile.exists():
 M=len(labels);fin=np.zeros(M,dtype=bool);per=np.zeros((M,n),np.uint8)
 for i in range(2*n):
  for s in (1,-1):
   ix=(i+s*np.arange(n))%(2*n);r=np.flatnonzero(~fin);q=ix%n;subset=r[np.where(ix[0]>=n,len(coarse)-2-labels[r,q[0]],labels[r,q[0]])==old[r,0]];res=np.where(ix>=n,len(coarse)-2-labels[subset[:,None],q],labels[subset[:,None],q]);sel=subset[np.all(res==old[subset],axis=1)];per[sel]=q;fin[sel]=True
 assert fin.all();np.save(permfile,per)
else:per=np.load(permfile)
dg=np.empty((len(labels),n));dg[np.arange(len(labels))[:,None],per]=src['d0'][par];np.savez(w/sys.argv[2],x=x,area=src['area'],d0=dg,d1=src['d1'],d2=src['d2'])
