import numpy as np,json,sys,time
from pathlib import Path
from itertools import combinations
from fractions import Fraction
from scipy.linalg import cho_solve,cho_factor
from scipy.sparse import csr_matrix
import scipy.optimize._highspy._core as hc
from verify_double import get_boundary,DIRECTIONS
file=Path(sys.argv[1]);phase=Path(sys.argv[2]);dest=Path(sys.argv[3]);base,e=get_boundary(file);src=json.loads(phase.read_text());n=base['n'];m=n+1;T=base['T'];Q=src['Q'];L=len(src['leaves']);sg=np.r_[-1,np.ones(n-1)];ia,ja=np.triu_indices(n,1);A=len(ia);wb=np.zeros((m,m));wb[ia,ja]=np.array(e)/T;wb-=wb.T.copy();pc=np.array(src['c'])/Q;wb[:-1,-1]=-pc;wb[-1,:-1]=pc
V=[]
for k in range(n+1):
 a=np.ones(n);a[:k]=-1;V.append(np.r_[-a[-1],a[:-1]])
V=np.array(V);K=len(V);splits={tuple(x['path']):x['pair'] for x in src['splits']}
R=[];d=[];HS=[];left=[];diag=[]
for le in src['leaves']:
 H=.5j*wb;ds=np.array(le['d'])/Q;I=np.arange(m);H[I,I]=ds;available=1-ds[:-1].sum();path=tuple(le['path'])
 for k,(a,t) in enumerate(zip(path,le['t'])):
  i,j=splits[path[:k]];assert j<n;dx,dy=DIRECTIONS[a];H[i,j]-=t*(dx+1j*dy)/(2*Q);H[j,i]=H[i,j].conj();available+=t/Q*(1.306 if dx and dy else .923)
 R.append(cho_solve(cho_factor(H[:-1,:-1]),np.eye(n)).real);d.append(available);HS.append(H);diag.append(ds);left.append(available-ds[-1]);
R=np.array(R);d=np.array(d);HS=np.array(HS);diag=np.array(diag);left=np.array(left);right=1/np.sqrt(diag);Dmax=6.e-4
# Variables V as skew coefficients, changes in c0 and c1 with respect to basepc and changes in apex diagonals.
fixdiag=False; dstart=A+2*n;nv=dstart+(0 if fixdiag else L*m);X0=np.zeros(nv);obj=np.r_[np.zeros(A),2*sg/3,sg/3,np.zeros(nv-dstart)];q0=pc@sg
h=hc._Highs();h.setOptionValue('log_to_console',False);h.setOptionValue('threads',1);h.setOptionValue('presolve','off')
bounds=np.r_[np.full(A,Dmax),np.full(2*n,.002),np.full(nv-dstart,.0005)];h.addVars(nv,-bounds,bounds);ix=np.arange(nv,dtype='int32');h.changeColsCost(nv,ix,-obj)
if not fixdiag:
 for k,a in enumerate(left):h.addRow(-np.inf,a,m,np.arange(dstart+k*m,dstart+(k+1)*m,dtype='int32'),np.ones(m))

def vals(x,der=False):
 S=np.zeros((n,n));S[ia,ja]=x[:A];S-=S.T.copy();z=pc+x[A:A+n]-.5*V@S.T;g0=np.einsum('lij,kj->lki',R,z);norm=np.sqrt(np.maximum(1e-30,np.einsum('lki,ki->lk',g0,z))/(4*d[:,None]));
 mats=HS.copy();mats[:,ia,ja]+=.5j*x[:A];mats[:,ja,ia]-=.5j*x[:A];mats[:,:-1,-1]-=.5j*x[A+n:A+2*n];mats[:,-1,:-1]+=.5j*x[A+n:A+2*n];
 if not fixdiag:mats[:,np.arange(m),np.arange(m)]+=x[dstart:].reshape(L,m)
 M=mats*right[:,:,None]*right[:,None,:];
 if der:va,UV=np.linalg.eigh(M);EV=va[:,0];u=UV[:,:,0]*right
 else:EV=np.linalg.eigvalsh(M)[:,0]
 if not der:return max(norm.max()-1,-EV.min())
 As=[];bs=[]
 kk=np.argwhere(norm>1.0+1.e-8)
 if not len(kk):kk=np.argwhere(norm>norm.max()-.0001)
 if len(kk)>30:
  rank=np.argsort(norm[kk[:,0],kk[:,1]]);kk=kk[np.r_[rank[-18:],rank[::max(1,len(rank)//12)]]]
 for l,k in kk:
  a=np.zeros(nv);g=g0[l,k]/(4*d[l]*norm[l,k]);a[:A]=-.5*(g[ia]*V[k,ja]-g[ja]*V[k,ia]);a[A:A+n]=g;As.append(a);bs.append(1-pc@g)
 for l in range(L):
  a=np.zeros(nv);z=u[l];a[:A]=(z[ia].conj()*z[ja]).imag;a[A+n:A+2*n]=-(z[:-1].conj()*z[-1]).imag
  if not fixdiag:a[dstart+l*m:dstart+(l+1)*m]=-np.abs(z)**2
  As.append(a);bs.append((z.conj()@HS[l]@z).real)
 return np.array(As),np.array(bs)

cur=np.zeros(nv);best=np.zeros(nv);ii=np.arange(nv,dtype=np.int32);f=Fraction(base['rho']);ts=time.monotonic();print('init',L,nv,q0,vals(cur),float(f)*np.pi**2,flush=True);h.changeColsBounds(nv,ii,-bounds,bounds)
for it in range(240):
 ca,bb=vals(cur,True);ca=csr_matrix(ca);h.addRows(len(bb),np.full(len(bb),-np.inf),bb,ca.nnz,ca.indptr,ca.indices,ca.data);h.run();pr=h.getSolution();xp=np.array(pr.col_value);assert max(abs(xp))<1
 # convex feasible segment: consider LP solution and more moderate local aggregation of past proposals.
 if it==0:mom=xp.copy()
 else:mom=.80*mom+.20*xp
 for dd in ([xp-best,mom-best] if it%4==0 else [mom-best]):
  lo,hi=0,1
  if dd@obj<=0:continue
  for k in range(14):
   mid=(lo+hi)/2
   if vals(best+dd*mid)<=-2e-11:lo=mid
   else:hi=mid
  if lo>0:best+=dd*lo
 if it%3==0:cur=best+(xp-best)*.15
 elif it%3==1:cur=mom
 else:cur=xp
 if it in (5,10,18,27,42,65,95,135,185):
  j=min(1.35**(it//8),4);h.changeColsBounds(nv,ii,best-bounds*j,best+bounds*j)
 if it%3==0:
  sol=q0+best@obj; score=(float(f)+sol/(2*n))*np.pi**2;print(it,'q',sol,'area',score,'relax',xp@obj+q0,'sec',round(time.monotonic()-ts,1),flush=True);np.savez(dest,x=best,phase=str(phase),base=str(file),fixed=fixdiag)
