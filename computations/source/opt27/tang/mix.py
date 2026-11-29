import numpy as np,sys,time
from pathlib import Path
from scipy.optimize import minimize_scalar
r=Path(__file__).resolve().parents[1];src=r/'bulk';A=np.load(sys.argv[1]);B=np.load(sys.argv[2]);root=Path(sys.argv[3]);grid=[.25,.5,.75,.95,.99];arr=[];s=[];M=[];bestval=0;tm=time.monotonic()
for l in range(3):
 q=np.load(src/f'real{l}.npz');R=q['rr'];n=int(q['n']);J,K=np.triu_indices(n,1);ids=q['ids'];den=q['den'];data=[]
 for v in (A,B):
  x=np.r_[v['x'],0];w=np.where(den>0,x[ids]/np.maximum(den,1),0);d=v[f'd{l}'];d/=d.sum(1)[:,None];data.append((w,d))
 M.append((R,n,J,K,data));s.append(np.zeros((2,len(R))))
 if l==2: obj=(data[0][0]@q['weight'],data[1][0]@q['weight']);obj=np.array(obj)*np.pi**2/(128*n*n);print('objectives',obj,flush=True)
for l,(R,n,J,K,data) in enumerate(M):
 for a in range(0,len(R),240):
  b=min(len(R),a+240)
  for v,(w,d) in enumerate(data):
   H=np.zeros((b-a,n,n),complex);sd=np.sqrt(d[a:b]);H[:,J,K]=.5j*w[R[a:b]]/(sd[:,J]*sd[:,K]);H+=H.conj().swapaxes(1,2);s[l][v,a:b]=-np.linalg.eigvalsh(H)[:,0]
 print('endpoints norm',l,s[l].max(1),flush=True)
# Scale each endpoint form locally to its actually verified maximum with the supplied diagonals. Same convex combination of the strengthened PSD witnesses.
for mix in grid:
 p=mix; worst=0; work=[]
 for l,(R,n,J,K,data) in enumerate(M):
  upper=(1-p)*s[l][0]+p*s[l][1]; inds=np.argsort(upper)[::-1];idx=0;sampled=0;leveltop=0;w=(1-p)*data[0][0]+p*data[1][0];D=(1-p)*data[0][1]+p*data[1][1];
  for i in range(0,len(inds),240):
   jj=inds[i:i+240];
   if upper[jj[0]]<max(worst,leveltop)-1e-9:break
   # Each source cost s_i, hence diagonal*s_i provides same normalized PSD. Renormalize diag to trace 1.
   d=(data[0][1][jj]*((1-p)*s[l][0,jj,None])+data[1][1][jj]*(p*s[l][1,jj,None]))/upper[jj,None];D[jj]=d
   sd=np.sqrt(d);H=np.zeros((len(jj),n,n),complex);H[:,J,K]=.5j*w[R[jj]]/(sd[:,J]*sd[:,K]);H+=H.conj().swapaxes(1,2);vals=-np.linalg.eigvalsh(H)[:,0];leveltop=max(leveltop,vals.max());sampled+=len(jj)
  worst=max(worst,leveltop);d=(data[0][1]*((1-p)*s[l][0,:,None])+data[1][1]*(p*s[l][1,:,None]))/upper[:,None];work.append(d)
 value=((1-p)*obj[0]+p*obj[1])/worst;print('mix',mix,'score',value,'norm',worst,'time',round(time.monotonic()-tm,2),flush=True)
 if value>bestval:
  bestval=value;np.savez(root,x=((1-p)*A['x']+p*B['x'])/worst,area=value,**{f'd{l}':d for l,d in enumerate(work)})
