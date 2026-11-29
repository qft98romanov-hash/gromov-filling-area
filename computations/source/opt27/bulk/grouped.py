"""Pencils grouped by angular and radial indices, with independently learned levelwise diagonal pencils."""
import numpy as np,sys,time
from scipy.optimize import linprog
st=time.monotonic();typ,tag,basefile,otherfile=sys.argv[1:];rng=np.random.default_rng(99);base=np.load(basefile);other=np.load(otherfile);x0=base['x'];dx=other['x']-x0;zones=np.zeros(len(x0),int);lvl=zones.copy();G=[]
for l in range(3):
 q=np.load(f'{typ}{l}.npz');n=int(q['n']);ids=q['ids'];den=q['den'];a=den==1;k,ia,ib=q['keys'][a].T;g=q['grid'];rad=np.maximum(abs(g[ia]+g[ia+1]),abs(g[ib]+g[ib+1]))/(8*n);ang=(6*k>n).astype(int)+(3*k>n).astype(int);zones[ids[a]]=6*l+2*ang+(rad>[.70,.925,.96][l]);lvl[ids[a]]=l;D=base[f'd{l}'];D=D/D.sum(axis=1)[:,None];E=other[f'd{l}'];E=E/E.sum(axis=1)[:,None]-D;G.append((l,n,q['rr'],ids,den,D,E))
Z=np.array([x0]+[np.where(zones==t,dx,0.) for t in np.unique(zones)]+[.002*x0*(lvl==t) for t in (0,1)]+[0*x0 for i in range(3)]);M=len(Z);act=np.zeros(M);A=[];bs=[];active=[None]*3;best=0;a=np.zeros(M);sample=[]
for l,n,rr,ids,den,d,e in G:
 q=np.load(f'{typ}{l}.npz');w=np.where(den>0,Z[:,ids]/np.maximum(1,den),0);j,k=np.triu_indices(n,1);sample.append((w,j,k));
 if l==2:act=np.bincount(ids+1,q['weight']/np.maximum(1,den),minlength=len(x0)+1)[1:]@Z.T*np.pi**2/(128*n*n)
for it in range(100):
 full=(it%10==0);ns=[];di=[]
 for l,n,rr,ids,den,d,e in G:
  w,j,k=sample[l];ww=w[0]+a@w;D=d+a[l-3]*e;di.append(D);rows=np.arange(len(rr)) if full else active[l]
  def eig(s,vec=False):
   iv=1/np.sqrt(D[s]);p=rr[s];cm=.5j*ww[p]*iv[:,j]*iv[:,k];h=np.zeros((len(cm),n,n),complex);h[:,j,k]=cm;h+=h.conj().swapaxes(1,2)
   if vec:return np.linalg.eigh(h)[1][:,:,0]*iv
   return -np.linalg.eigvalsh(h)[:,0]
  N=np.concatenate([eig(s) for s in np.array_split(rows,1+len(rows)//500)]);ns.append(N.max());order=np.argsort(N);hi=order[-75:];ix=order[N[order]>max(.999,N.max()-.003)];rest=np.setdiff1d(ix,hi);selected=np.r_[hi,rng.choice(rest,min(65,len(rest)),replace=False)];s=rows[selected];v=eig(s,True);dm=abs(v)**2;wm=-np.imag(v[:,j].conj()*v[:,k]);co=np.stack([(wm*wt[rr[s]]).sum(1) for wt in w],axis=1);C=(dm*d[s]).sum(1)+co[:,0];co[:,l-3]+=(dm*e[s]).sum(1);A.append(-co);bs.append(C)
  if full:
   h=order[-1500:];rest=order[-min(len(N),12000):-1500];active[l]=np.sort(np.r_[h,rng.choice(rest,min(1200,len(rest)),replace=False)])
 score=(act[0]+a@act)/max(ns)
 if full and score>best:
  best=score;np.savez(tag,x=(x0+a@Z)/max(ns),area=best,alpha=a,**{f'd{l}':d0 for l,d0 in enumerate(di)})
 print(it,full,round(best,9),round(score,9),round(act[0]+a@act,9),[round(float(t),7) for t in ns],round(time.monotonic()-st,1),flush=True)
 AA=np.vstack(A);b=np.concatenate(bs);s=linprog(-act,A_ub=AA,b_ub=b,bounds=[(-.02,.02)]+[(-1.0,2.25)]*(M-4)+[(0,1)]*3,method='highs');
 if not s.success:break
 a=s.x
