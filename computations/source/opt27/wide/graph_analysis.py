import numpy as np,json,time,sys
from pathlib import Path
from scipy.sparse import csr_matrix,save_npz
DIR=Path(__file__).resolve().parent;P=DIR.parent/'bulk';pl=np.load(DIR/'graph28.npz');K=len(pl['indices']);ix=pl['indices'];cell=np.fromfile(DIR/'graph28.bin','u1').reshape(K,(K+7)//8);ind=[];length=[]
for a in np.array_split(cell,45):
 b=np.unpackbits(a,axis=1,bitorder='little')[:,:K];u,v=np.nonzero(b);ind.extend(v.tolist());length.extend(np.sum(b,axis=1).tolist())
ptr=np.r_[0,np.cumsum(length)];vv=np.asarray(ind,dtype=np.int32);A=csr_matrix((np.ones(len(vv),bool),vv,ptr),shape=(K,K));print('symmetric',(A!=A.T).nnz,'self',A.diagonal().sum(),'no t in explicit',np.sum(np.array(length)==0),flush=True);assert (A!=A.T).nnz==0;save_npz(DIR/'graph28csr.npz',A);np.savez(DIR/'graph28indices.npz',ptr=ptr.astype(np.int32),idx=ix[vv].astype(np.int32),src=ix.astype(np.int32),core=pl['core'])
seed=np.load(sys.argv[1]);x=seed['x'];UU=[]
for l in range(3):
 d=np.load(P/f'real{l}.npz');rr=d['rr'];ids=d['ids'];den=d['den'];p=np.r_[x,0][ids]/np.maximum(1,den);p[den==0]=0;n=int(d['n']);I,J=np.triu_indices(n,1);dg=seed[f'd{l}'];res=[]
 for st in range(0,len(rr),200):
  q=rr[st:st+200];D=1/np.sqrt(dg[st:st+200]);H=np.zeros((len(q),n,n),complex);H[:,I,J]=.5j*D[:,I]*D[:,J]*p[q];H+=H.conj().swapaxes(1,2);res.extend(-np.linalg.eigvalsh(H)[:,0]);
 UU.append(np.array(res));print(n,len(res),'worst',max(res),flush=True)
u0=max(UU[0]);u1=UU[1][ix];u2=max(UU[2]);maxvals=np.zeros(K);pairs=np.zeros(K,int)-1
for i in range(K):
 li=vv[ptr[i]:ptr[i+1]]
 if len(li): ti=li[np.argmax(u1[li])];pairs[i]=ti;maxvals[i]=u1[ti]
 if pl['core'][i] and u0>maxvals[i]:pairs[i]=-1;maxvals[i]=u0
assert np.all(maxvals>0)
combo=(u1+maxvals)/2;ca=np.argsort(u1)[::-1][:15];print('largest parent pure values',list(zip(ix[ca],u1[ca].round(8),maxvals[ca].round(8),pl['core'][ca])),flush=True);print('pure',u0,u1.max(),u2,'coupled',combo.max(),'candidates total max',max(u0,u2,combo.max()),flush=True)
print('close rows one parent',sum(u1>.9999),'among them strong',sum((u1>.9999)&~pl['core']),'genuine gain for potentially high', np.sum((u1>.9995)&(maxvals<.999)),flush=True)
np.savez(DIR/'graph28cost.npz',u0=UU[0],u1=UU[1],u2=UU[2],bound=maxvals,partners=pairs)
