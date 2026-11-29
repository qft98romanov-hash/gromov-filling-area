from pathlib import Path
import sys,numpy as np,json,math
R=Path(__file__).resolve().parents[2];src=R/'opt26/fuse';sys.path.insert(0,str(src/'oriented'))
from weights import key,geometric_weights
for lev in (0,1,2):
 root=Path(sys.argv[1]) if len(sys.argv)>1 else src/'verified-primal-final';z=json.loads((root/f'optimized-L{lev}.json').read_text());p=np.array(z['p'])/z['T'];n=z['n'];g=z['grid'];coeff=geometric_weights(n,g)[0];ks=sorted(coeff);wt=np.array([coeff[k] for k in ks]);rr=np.load((R/'opt27/wide/patterns28-3.npz') if lev==1 and z.get('band')==3 else src/f'data{lev}.npz')['rr']; i,j=np.triu_indices(n,1);d=np.array(z['d'])/z['T'];d=d/d.sum(1)[:,None];m=len(rr);A=np.zeros((m,n,n),dtype=complex);A[:,i,j]=1j*p[rr];A=A+A.conj().transpose(0,2,1);A/=np.sqrt(4*d[:,:,None]*d[:,None,:]);iss=np.arange(n); coeff=geometric_weights(n,g)[0]; core=(len(g)-2)//2
 if lev==0:
  vals,V=np.linalg.eigh(A); # Hconstraint D+iW/2 >=0
  center=np.array([(u==core)+(v==core) for k,u,v in ks]); jj=center[rr];M=((jj[:,0]+jj[:,1]-jj[:,n-1])//2);mask=np.hstack([M[:,None],jj[:,:n-1]-M[:,None]]);assert (mask[:,i]+mask[:,j]==jj).all(); print('ranges',vals[:,0].min(),vals[:,0].max(),np.unique(mask,axis=0).shape,flush=True)
  for freq in range(1,14,2):
   theta=np.pi*freq*np.arange(14)/14;G=np.array([np.cos(theta),np.sin(theta)]).T[None,:,:]*mask[:,:,None]/np.sqrt(d[:,:,None]);B=V.conj().transpose(0,2,1)@G;s=1+vals
   H=B.conj().transpose(0,2,1)@(B/s[:,:,None]);q=np.linalg.eigvalsh(H)[:,-1];t=1/q.max();idx=q.argmax();print(freq,'allowed',t,'worst',idx,'spectral gap worst',s[idx,0],flush=True)
 else:
  for f in range(1,14,2):
   cm=np.array([np.sin(np.pi*f*k/(28 if lev==1 else 56))*(u==core and v==core and ((k%2==1) if lev==1 else (k%4==2)))/(1 if lev==1 else 2) for k,u,v in ks]); print('direct objective',n,f,np.pi**2*wt@cm/(128*n*n),flush=True)
