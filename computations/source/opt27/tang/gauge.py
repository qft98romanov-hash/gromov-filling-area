from pathlib import Path
import numpy as np,json,sys,time
from itertools import combinations
from fractions import Fraction
from scipy.linalg import cho_solve,cho_factor,orth
from scipy.optimize import minimize
from verify_double import get_boundary,DIRECTIONS
file=Path(sys.argv[1]);phase=Path(sys.argv[2]);dest=Path(sys.argv[3]);base,e=get_boundary(file);src=json.loads(phase.read_text());n=base['n'];m=n+1;T=base['T'];Q=src['Q'];L=len(src['leaves']);kg=int(sys.argv[4]) if len(sys.argv)>4 else 7;sg=np.r_[-1,np.ones(n-1)];ia,ja=np.triu_indices(n,1);pc=np.array(src['c'])/Q;wb=np.zeros((m,m));wb[ia,ja]=np.array(e)/T;wb-=wb.T.copy();wb[:-1,-1]=-pc;wb[-1,:-1]=pc
V=[]
for k in range(n+1):
 a=np.ones(n);a[:k]=-1;V.append(np.r_[-a[-1],a[:-1]])
V=np.array(V);K=len(V);splits={tuple(x['path']):x['pair'] for x in src['splits']}
R=[];d=[];HS=[];diag=[];direc=[]
for le in src['leaves']:
 H=.5j*wb;ds=np.array(le['d'])/Q;I=np.arange(m);H[I,I]=ds;available=1-ds[:-1].sum();path=tuple(le['path'])
 for k,(a,t) in enumerate(zip(path,le['t'])):
  i,j=splits[path[:k]];assert j<n;dx,dy=DIRECTIONS[a];H[i,j]-=t*(dx+1j*dy)/(2*Q);H[j,i]=H[i,j].conj();available+=t/Q*(1.306 if dx and dy else .923)
 R.append(cho_solve(cho_factor(H[:-1,:-1]),np.eye(n)).real);d.append(available);HS.append(H);diag.append(ds);EV,U=np.linalg.eigh(H/np.sqrt(ds[:,None]*ds));u=U[:,:4]/np.sqrt(ds[:,None]);direc.extend([u[:n].real.T,u[:n].imag.T]);
R=np.array(R);d=np.array(d);HS=np.array(HS);diag=np.array(diag);right=1/np.sqrt(diag);direc=np.row_stack(direc);du=np.linalg.svd(direc,full_matrices=False)[2][:kg];B=[]
for a,b in combinations(du,2):
 u=np.outer(a,b);B.append(u-u.T)
B.append(wb[:n,:n]/np.linalg.norm(wb[:n,:n]));B=np.array(B);nb=len(B);BV=.5*V@B.transpose(0,2,1);gsq=np.concatenate((np.full(nb,.006),np.full(2*n,.0005),np.full(L,.002)));N=len(gsq);obj=np.r_[np.zeros(nb),2*sg/3,sg/3,np.zeros(L)]*gsq;Hscale=np.arange(m);dmat=-diag.copy();dmat[:,-1]=diag[:,:-1].sum(1);dmat/=abs(dmat[:,-1,None]);Nlines=L*K;nz=0
# For optimization use min eigenvalues at all phase-sector endpoints and Schur ellipsoids at all ordered vertices.
cache={}
def val(x):
 if 'x' in cache and np.array_equal(cache['x'],x):return cache['f'],cache['g']
 xp=x*gsq;v=xp[:nb];p0=pc+xp[nb:nb+n];p1=pc+xp[nb+n:nb+2*n];ss=xp[nb+2*n:]; zz=p0-np.tensordot(v,BV,axes=1);Rz=R@zz.T;norm=np.einsum('lnk,kn->lk',Rz,zz)/(4*d[:,None]);gx=Rz.transpose(0,2,1)/(2*d[:,None,None]);VV=np.tensordot(v,B,axes=1)
 MM=HS.copy();MM[:,:n,:n]+=.5j*VV;MM[:,:n,n]-=.5j*(p1-pc);MM[:,n,:n]+=.5j*(p1-pc);MM[:,Hscale,Hscale]+=ss[:,None]*dmat;va,vec=np.linalg.eigh(MM*right[:,:,None]*right[:,None,:]);u=vec[:,:,0]*right;ff=np.r_[(1-norm).ravel(),va[:,0]];grad=np.zeros((len(ff),N));grad[:Nlines,:nb]=np.einsum('lkn,bkn->lkb',gx,BV).reshape(Nlines,nb);grad[:Nlines,nb:nb+n]=-gx.reshape(Nlines,n);gr0=-(u[:,ia].conj()*u[:,ja]).imag;grad[Nlines:,:nb]=gr0@B[:,ia,ja].T;grad[Nlines:,nb+n:nb+2*n]=(u[:,:n].conj()*u[:,n,None]).imag;grad[np.arange(Nlines,Nlines+L),np.arange(nb+2*n,N)]=np.sum(abs(u)**2*dmat,axis=1);grad*=gsq;cache.update(x=x.copy(),f=ff,g=grad);return ff,grad
x0=np.zeros(N);x0[nb:nb+n]=x0[nb+n:nb+2*n]=-pc*.04/gsq[nb:nb+n];print('vars',N,'min',val(x0)[0].min(),flush=True);call=[0];best=[0]
def step(x):
 call[0]+=1
 if call[0]%12==0:print(call[0],x@obj,val(x)[0].min(),flush=True)
 if val(x)[0].min()>-1e-11 and x@obj>best[0]:best[0]=x@obj;xp=x*gsq;np.savez(dest,V=np.tensordot(xp[:nb],B,axes=1),c0=pc+xp[nb:nb+n],c1=pc+xp[nb+n:nb+2*n],dd=xp[nb+2*n:,None]*dmat)
res=minimize(lambda x:-100*(x@obj),x0,jac=lambda x:-100*obj,method='SLSQP',bounds=[(-8,8)]*len(x0),constraints=[{'type':'ineq','fun':lambda x:val(x)[0],'jac':lambda x:val(x)[1]}],callback=step,options={'ftol':1e-9,'maxiter':200,'disp':True});x=res.x;xp=x*gsq;Vv=np.tensordot(xp[:nb],B,axes=1);print('res',res.success,x@obj,val(x)[0].min(), 'maxV',abs(Vv).max(),'area',(float(Fraction(base['rho']))+(pc@sg+x@obj)/(2*n))*np.pi**2,flush=True);np.savez(str(dest)+'.end',V=Vv,c0=pc+xp[nb:nb+n],c1=pc+xp[nb+n:nb+2*n],dd=xp[nb+2*n:,None]*dmat)
