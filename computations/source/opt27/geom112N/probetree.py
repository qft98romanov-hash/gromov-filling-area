from pathlib import Path
import numpy as np,sys,time
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r.parent.parent/'opt26'/'cap'));from conditional import certify_numerically
z=np.load(r/'data112.npz');rr=z['rr'];p=np.load(r/'prepared112-1.npz')['p'];x=np.load(r/'candidate.npy');p[z['free']]+=x;ids=np.arange(112);j,k=np.triu_indices(112,1)
def data(row):
 B=np.zeros((112,112));B[j,k]=p[rr[row]];return B-B.T
def assess(row,states):
 value,v,G=certify_numerically(data(row),states,3e-8,stop=.999975);dg=np.maximum(G.diagonal().real,1e-10);ds=v[:112].clip(1e-10);cor=abs(G)/np.sqrt(dg*dg[:,None]);rank=(ds[j]*ds[k]/(ds[j]+ds[k]))*np.maximum(1.-cor[j,k],0.)**2
 for i0,k0,_ in states:rank[(j==i0)&(k==k0)]=-1
 h=rank.argmax();return value,(int(j[h]),int(k[h]))
rootv=[];pairs=[];start=time.monotonic()
for i in range(len(rr)):
 a,pair=assess(i,[]);rootv.append(a);pairs.append(pair);print('root',i,a,pair,round(time.monotonic()-start,1),flush=True)
for i in np.argsort(rootv)[::-1][:5]:
 rr0=[]
 for kk in range(8):
  v,_=assess(i,[(*pairs[i],kk)]);rr0.append(v)
 print('first split',i,rootv[i],np.round(rr0,6),flush=True)
