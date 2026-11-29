import numpy as np,sys
sys.path.insert(0,'../../opt26/fuse/oriented');from weights import key
src,dst,cap,out=sys.argv[1:];pseed=np.load(cap)['x'];N=np.load(f'{dst}2.npz')['ids'].max()+1;x=np.zeros(N)
for l in range(3):
 a=np.load(f'{src}{l}.npz');b=np.load(f'{dst}{l}.npz');g=a['grid'];h=b['grid'];n=int(a['n']); idx=np.searchsorted(g,(h[:-1]+h[1:])*.5)-1;lookup={tuple(k):j for j,k in enumerate(a['keys'])};code=[lookup[key(n,k,idx[u],idx[v],len(g)-1)] for k,u,v in b['keys']];p=np.where(a['den']>0,pseed[a['ids']]/np.maximum(a['den'],1),0);new=b['den']==1;x[b['ids'][new]]=p[np.asarray(code)[new]]
np.savez(out,x=x)
