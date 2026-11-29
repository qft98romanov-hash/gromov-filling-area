from pathlib import Path
from types import SimpleNamespace
import ctypes as ct,numpy as np,sys,time
w=Path(__file__).resolve().parent;r=w.parents[2];b=w.parents[1]/'bulk';lib=ct.CDLL(str(r/'opt26/fuse/angles.so')).angles;ip=lambda a:a.ctypes.data_as(ct.c_void_p);lib.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_longlong,ct.c_void_p];u=np.load(sys.argv[1]);v=np.load(sys.argv[2]);t=float(sys.argv[3]);x=np.r_[(1-t)*u['x']+t*v['x'],0];scores=[];start=time.monotonic()
for l in range(3):
 f=np.load(b/f'fine{l}.npz');n=int(f['n']);rr=f['rr'];j,k=np.triu_indices(n,1);ids=f['ids'];den=f['den'];weights=np.ascontiguousarray(np.where(den>0,x[ids]/np.maximum(den,1),0));D=(1-t)*u[f'd{l}']+t*v[f'd{l}'];D/=D.sum(1)[:,None];heads=[];vs=[];inds=[]
 for sel in np.array_split(np.arange(len(rr)),1+len(rr)//200):
  R=rr[sel];H=np.zeros((len(sel),n,n),complex);sq=1/np.sqrt(D[sel]);H[:,j,k]=weights[R]*.5j*sq[:,j]*sq[:,k];H+=H.conj().swapaxes(1,2);ev=np.linalg.eigvalsh(H);cand=np.where(-ev[:,0]>.9995)[0];
  if not len(cand):continue
  q=sel[cand];Z=np.zeros((len(q),n,2),np.int32);R=np.ascontiguousarray(rr[q]);ini=np.ascontiguousarray(np.linalg.eigh(H[cand])[1][:,:,0]);lib(len(q),n,ip(R),ip(weights),ip(ini),12,40,382,ip(Z));aa,bb=np.moveaxis(Z.astype(np.int64),2,0);det=aa[:,j]*bb[:,k]-bb[:,j]*aa[:,k];score=np.sum(weights[R]*det,axis=1)/1e10;vs.extend(score);inds.extend(q)
 a=np.array(vs);inds=np.array(inds);print(l,'rank2 max',a.max(),'num tests',len(a),'above',[(t,int(sum(a>t))) for t in [1,1.00005,1.0001,1.0002,1.00035,1.0005]],'critical',inds[np.argsort(a)[-5:]],'sec',time.monotonic()-start,flush=True);scores.append(a.max())
 if l==2:
  A=np.sum(f['weight']*weights)*np.pi**2/(128*n*n);print('raw',A,'best POSSIBLE with these weights',A/max(scores),flush=True)
