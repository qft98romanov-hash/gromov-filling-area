from pathlib import Path
import os,sys,json,bisect,itertools
from itertools import combinations
import numpy as np
from scipy.linalg import cho_solve,cho_factor
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
root=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(root/'opt26'/'cap'/'oriented'))
from geom import profiles
from weights import key
file=Path(sys.argv[1]); out=Path(sys.argv[2]);spec=json.loads(file.read_text());n=spec['n'];g=spec['grid']; nb=len(g)-1;T=spec['T'];keys,_,pats=profiles(n,g,spec['band']); kd={q:i for i,q in enumerate(keys)};pd={x:i for i,x in enumerate(pats)};P=list(combinations(range(n),2));ii,ij=np.triu_indices(n,1);zy=np.array(spec['p'])/T;nvar=3*n
codes=np.array([[[kd.get(key(n,k,s,t,nb),-1) for t in range(nb)] for s in range(nb)] for k in range(n)]);pure=4*n-np.abs(8*np.arange(n)-4)
Z,YY,dd=[],[],[]; sx=[]
for a in range(n+1):
 for b in range(a,n+1):
  if a==n or b==0:continue
  phases=([0]*a+[1]*(b-a)+[2]*(n-b));phases=np.array([2-phases[-1]]+phases[:-1]);pos=pure+6*(phases-1); lab=np.searchsorted(g,pos,side='right')-1
  if min(lab)<0 or max(lab)>=nb:continue
  cyc=list(lab)+list(nb-1-lab);ix=list(range(n))*2
  canon,perm=min((tuple((v+v)[k:k+n]),(u+u)[k:k+n]) for u,v in [(ix,cyc),(ix[::-1],cyc[::-1])] for k in range(2*n));ca=np.array(canon);idx=pd[tuple(codes[ij-ii,ca[ii],ca[ij]])];d=np.empty(n);d[perm]=np.array(spec['d'][idx])/T;d/=d.sum();edges=codes[ij-ii,lab[ii],lab[ij]];w=np.zeros((n,n));w[ii,ij]=zy[edges];w-=w.T.copy()
  e=-np.linalg.eigvalsh(0.5j*w/np.sqrt(d[:,None]*d)).min();extra=.45*(1-e);D=(1-extra)*d;H=np.diag(D)+0.5j*w;R=cho_solve(cho_factor(H),np.eye(n)).real
  Z.append(R/(4*extra));YY.append(3*np.arange(n)+phases);dd.append(np.r_[D,extra]);sx.append((a,b))
Z=np.array(Z);YY=np.array(YY);dd=np.array(dd);N=len(Z)
# Every chosen column is tested in its compatible discrete window.
C=np.tile([.125,.75,.125],n);C[:3]=[-.125,-.625,0];C[3:6]=[.125,.625,0];valid=np.unique(YY);C=np.delete(C,[],axis=0); scale=1e-4
print('rows',N,'smallest budget',dd[:,-1].min(),'positive entries',sum(C!=0),flush=True)
base=float(__import__('fractions').Fraction(spec['rho']))*np.pi**2
import scipy.optimize._highspy._core as hc
h=hc._Highs();h.setOptionValue('log_to_console',False);h.setOptionValue('threads',1);h.setOptionValue('presolve','off');h.addVars(nvar,np.full(nvar,-.05),np.full(nvar,.05));ii=np.arange(nvar,dtype='int32');h.changeColsCost(nvar,ii,-C)
x=np.zeros(nvar);best=0;rows=0
for it in range(250):
 y=x[YY];G=np.einsum('ijk,ik->ij',Z,y);vv=np.maximum(1e-100,np.sum(G*y,axis=1))**.5;top=vv.max();value=(C@x)/max(1,top);score=base+value*np.pi**2/n
 if value>best:
  best=value;np.savez(out,x=x/max(1,top),diag=dd,ab=np.array(sx),value=value)
 if it==0:sel=np.arange(N)[:0]
 else:
  sel=np.flatnonzero(vv>=min(top*.8,1)-1e-7)
  if len(sel)>85:sel=sel[np.argsort(vv[sel])[-85:]]
 if len(sel):
  A=np.zeros((len(sel),nvar));A[np.arange(len(sel))[:,None],YY[sel]]=G[sel]/vv[sel,None];sp=csr_matrix(A);h.addRows(len(sel),np.full(len(sel),-np.inf),np.ones(len(sel)),sp.nnz,sp.indptr,sp.indices,sp.data);rows+=len(sel)
 h.run();sol=np.array(h.getSolution().col_value);upper=C@sol
 if it%15==0:print(it,'best',best,'area',base+best*np.pi**2/n,'upper',upper,'rows',rows,flush=True)
 if upper-best<1e-6:break
 if best and it%5:
  xb=np.load(out)['x'];x=xb+(sol-xb)*[.01,.04,.095,.2,.6][it%5]
 else:x=sol
