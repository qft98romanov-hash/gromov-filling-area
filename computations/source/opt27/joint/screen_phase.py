from pathlib import Path
import sys,json,time,numpy as np
here=Path(__file__).resolve().parent;root=here.parents[1]/'opt26'/'fuse';sys.path.insert(0,str(root.parent/'cap'));from conditional import certify_numerically
s=np.load(sys.argv[1]);tar=float(sys.argv[2]) if len(sys.argv)>2 else 6.0572;scale=tar/float(s['area']);x=s['x'][:312]*scale; print('area',tar,'scale',scale,flush=True);u=[];out=dict(x=x,area=tar)
for lev in range(3):
 f=np.load(root/f'data{lev}.npz');n=int(f['n']);p=np.r_[x,0][np.where(f['ids']<0,312,f['ids'])]*np.where(f['den']>0,1/np.maximum(1,f['den']),0);d=s[f'd{lev}'].copy();a,b=np.triu_indices(n,1);rr=f['rr'];H=np.zeros((len(rr),n,n),dtype=complex);H[:,a,b]=.5j*p[rr];H+=H.conj().transpose(0,2,1);q=1/np.sqrt(d);norm=-np.linalg.eigvalsh(H*q[:,:,None]*q[:,None,:])[:,0];bad=np.where(norm>1-1e-8)[0]
 for k in bad:
  B=2*H[k].imag;val,w,gram=certify_numerically(B,[],stop=.999998,max_mu=3e-8)
  if val<.99999999:d[k]=w/w.sum();continue
  sd=np.asarray(w[:n]);diag=np.maximum(np.diag(gram).real,1e-8);cor=abs(gram)/np.sqrt(diag[:,None]*diag[None,:]);ind=np.argmax((sd[a]*sd[b]/(sd[a]+sd[b]))*(1-np.minimum(1,cor[a,b]))**2);pair=[int(a[ind]),int(b[ind])];u.append((lev,int(k),val,pair))
 out[f'd{lev}']=d;print(lev,'raw',len(bad),'unresolved',len([r for r in u if r[0]==lev]),flush=True)
np.savez(here/'temp_phase.npz',**out);(here/'unresolved.json').write_text(json.dumps(u));print(u,flush=True)
