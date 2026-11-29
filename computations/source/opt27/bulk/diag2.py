"""Polish ellipsoidal witnesses at fixed current weights in near-active profiles."""
import numpy as np,time,sys
st=time.monotonic();typ,src,dst=sys.argv[1:4];seed=np.load(src);x=np.r_[seed['x'],0];out={'x':seed['x']};threshold=float(sys.argv[4]) if len(sys.argv)>4 else .997
maxcert=0
for l in range(3):
 q=np.load(f'{typ}{l}.npz');n=int(q['n']);jj,kk=np.triu_indices(n,1);raw=q['rr'];cells=np.where(q['den']>0,x[q['ids']]/np.maximum(q['den'],1),0);d=(seed[f'd{l}'] if f'd{l}' in seed else q['d']);d=d/d.sum(1)[:,None];diag=np.arange(n);num=0;oldw=0;neww=0;delta=[];
 for j in range(0,len(d),220):
  sl=slice(j,j+220);d0=d[sl];W=np.zeros((len(d0),n,n),dtype=complex);W[:,jj,kk]=.5j*cells[raw[sl]];W+=W.swapaxes(1,2).conj();iv=1/np.sqrt(d0);lam=-np.linalg.eigvalsh(W*iv[:,:,None]*iv[:,None,:])[:,0];oldw=max(oldw,lam.max());select=lam>threshold
  if not select.any():neww=max(neww,lam.max());continue
  num+=select.sum();neww=max(neww,lam[~select].max(initial=0));e0=d0[select];W=W[select];lam=lam[select];v=e0*lam[:,None];
  # Start strictly inside cone. Track central path for trace(D) - mu logdet(D+W).
  mu0=0.00015/n;v+=mu0*2
  for mu in [mu0,mu0*.12,mu0*.012,mu0*.0012]:
   for it in range(19):
    W[:,diag,diag]=v;inv=np.linalg.inv(W);g=mu*inv[:,diag,diag].real-1;h=mu*abs(inv)**2;step=np.linalg.solve(h,g[:,:,None])[:,:,0];decr=np.sqrt(np.maximum((g*step).sum(1)/mu,0));alpha=np.where(decr<.45,1.,1/(1+decr));v+=alpha[:,None]*step
    if decr.max()<.08:break
  W[:,diag,diag]=0;s=v.sum(1);rat=v/s[:,None];iv=1/np.sqrt(rat);new=-np.linalg.eigvalsh(W*iv[:,:,None]*iv[:,None,:])[:,0];sel=new<lam;dc=e0.copy();dc[sel]=rat[sel];d0[select]=dc;neww=max(neww,np.minimum(new,lam).max());delta.extend((lam-np.minimum(new,lam)).tolist())
 maxcert=max(maxcert,neww);out[f'd{l}']=d;print('diags',l,'count',num,'before-after',oldw,neww,'shift',np.quantile(delta,[0,.5,.8,1]) if delta else [],'time',round(time.monotonic()-st,1),flush=True)
out['x']=out['x']/(maxcert+1e-10);np.savez(dst,**out);print('scaler',maxcert,flush=True)
