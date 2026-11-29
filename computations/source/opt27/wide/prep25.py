import json,sys,time
import numpy as np
from pathlib import Path
from itertools import combinations
HERE=Path(__file__).resolve().parent;P=HERE.parent/'bulk';R=HERE.parents[1]/'opt26/fuse/oriented';sys.path.insert(0,str(R));from weights import key
n=28;S=np.load(sys.argv[1]);F=np.load(P/'real1.npz');FF=np.load(P/'real0.npz');grid=F['grid'];g0=FF['grid'];keys=F['keys'];m=len(grid)-1;M0=len(g0)-1;code={tuple(k):j for j,k in enumerate(keys)};look=np.zeros((n,m,m),np.int16);t=time.monotonic()
for k in range(1,n):
 for u in range(m):
  for v in range(m):look[k,u,v]=code.get(key(n,k,u,v,m),0)
j,k=np.triu_indices(n,1);labs=np.fromfile(P/'larger1.bin','u1').reshape(-1,n);labs=labs[labs[:,0]<5];N=len(labs);old=len(F['rr']);rr=np.lib.format.open_memmap('rr25.npy','w+',dtype=np.uint16,shape=(N,len(j)));dg=np.lib.format.open_memmap('d25.npy','w+',dtype='float64',shape=(N,28));dg[:old]=S['d1'];lb0=np.fromfile(P/'real0.bin','u1').reshape(-1,14);cs={row.tobytes():i for i,row in enumerate(lb0)};mid=np.searchsorted(g0,.25*(grid[1:]+grid[:-1]),side='right')-1;perm=[]
for sh in range(28):
 for sg in (1,-1):
  ix=(sh+sg*np.arange(14))%28;perm.append((ix%14,ix>=14))
# separate exact sufficiently cheap target norm for parent at base
z=S['x'];W=np.r_[z,0][FF['ids']]/np.maximum(1,FF['den']);W[FF['den']==0]=0;hh=[];rr0=FF['rr'];dg0=S['d0'];j0,k0=np.triu_indices(14,1)
for st in range(0,len(rr0),400):
 q=rr0[st:st+400];d=1/np.sqrt(dg0[st:st+400]);H=np.zeros((len(q),14,14),complex);H[:,j0,k0]=.5j*d[:,j0]*d[:,k0]*W[q];H+=H.conj().swapaxes(1,2);hh.extend(-np.linalg.eigvalsh(H)[:,0]);
hh=np.array(hh);dd=dg0*hh[:,None]
for st in range(0,N,1800):
 L=labs[st:st+1800];end=st+len(L);rr[st:end]=look[k-j,L[:,j],L[:,k]]
 if end>old:
  beg=max(st,old);LL=labs[beg:end];ln=len(LL);idx=np.arange(ln)
  for par in (0,1):
   A=mid[LL[:,par::2]].astype('u1');lex=np.full_like(A,M0);pe=np.zeros_like(A);
   for pm,fl in perm:
    opt=np.where(fl,M0-1-A[:,pm],A[:,pm]);ii=np.argmax(lex!=opt,axis=1);sel=opt[idx,ii]<lex[idx,ii];lex[sel]=opt[sel];pe[sel]=pm
   no=np.fromiter((cs[row.tobytes()] for row in lex),np.int32);pdiag=np.zeros((ln,14));pdiag[idx[:,None],pe]=dd[no];dg[beg:end,par::2]=.5*pdiag
  dx=dg[beg:end];dx/=dx.sum(1)[:,None]
 if st%18000==0:print(st,N,round(time.monotonic()-t,1),flush=True)
print('done',flush=True)
