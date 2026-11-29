from pathlib import Path
import sys,numpy as np
here=Path(__file__).resolve().parent;src=here.parent/'bulk';s=np.load(sys.argv[1]);X=np.r_[s['x'],0];print('objective saved',s.get('area'),flush=True)
for i in range(3):
 q=np.load(src/f'real{i}.npz');r=q['rr'];d=s[f'd{i}'];n=int(q['n']);j,k=np.triu_indices(n,1);ids=q['ids'];w=np.where(q['den']>0,X[ids]/np.maximum(q['den'],1),0);vals=[]
 for a in range(0,len(r),300):
  b=min(a+300,len(r));H=np.zeros((b-a,n,n),dtype=complex);sq=np.sqrt(1/d[a:b]);H[:,j,k]=.5j*w[r[a:b]]*sq[:,j]*sq[:,k];H+=H.conj().swapaxes(1,2);vals.extend(-np.linalg.eigvalsh(H)[:,0])
 print(i,np.max(vals),np.quantile(vals,[.9,.99,.999]),sum(np.array(vals)>.9995),flush=True)
