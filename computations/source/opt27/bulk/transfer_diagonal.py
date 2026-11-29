import numpy as np,sys,time
sys.path.insert(0,'../../opt26/fuse/oriented');from weights import key
src,dst,cap,out=sys.argv[1:];pseed=np.load(cap)['x'];N=np.load(f'{dst}2.npz')['ids'].max()+1;x=np.zeros(N); data={};start=time.monotonic()
for l in range(3):
 a=np.load(f'{src}{l}.npz');b=np.load(f'{dst}{l}.npz');g=a['grid'];h=b['grid'];n=int(a['n']);m=len(g)-1; idx=np.searchsorted(g,(h[:-1]+h[1:])*.5)-1;lookup={tuple(k):j for j,k in enumerate(a['keys'])};code=[lookup[key(n,k,idx[u],idx[v],len(g)-1)] for k,u,v in b['keys']];p=np.where(a['den']>0,pseed[a['ids']]/np.maximum(a['den'],1),0);new=b['den']==1;x[b['ids'][new]]=p[np.asarray(code)[new]]
 sa=np.fromfile(f'{src}{l}.bin','u1').reshape(-1,n);lb=idx[np.fromfile(f'{dst}{l}.bin','u1').reshape(-1,n)].astype('u1');oc={x.tobytes():j for j,x in enumerate(sa)};M=len(lb);d_src=np.load(cap)[f'd{l}'];D=np.empty((M,n));perms=[]
 for r in range(2*n):
  for s in (1,-1):
   ix=(r+s*np.arange(n))%(2*n);perms.append((ix%n,ix>=n))
 for j in range(0,M,1000):
  labs=lb[j:j+1000];lex=np.full(labs.shape,m,dtype='u1');perm=np.empty(labs.shape,int);ixr=np.arange(len(labs))
  for ix,flip in perms:
   opts=np.where(flip,m-1-labs[:,ix],labs[:,ix]);neq=lex!=opts;i=np.argmax(neq,axis=1);sel=lex[ixr,i]>opts[ixr,i];lex[sel]=opts[sel];perm[sel]=ix
  D[j+ixr[:,None],perm]=d_src[[oc[r.tobytes()] for r in lex]]
 data[f'd{l}']=D;print(l,round(time.monotonic()-start,1),flush=True)
np.savez(out,x=x,**data)
