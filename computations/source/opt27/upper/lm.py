from solve import *
from scipy.linalg import eigh
import itertools
qgoal=float(sys.argv[2]); rng=np.random.default_rng(1)
sel=np.flatnonzero(Y0>1e-12); raw=[rec[k] for k in sel]; y=Y0[sel]; m=len(y)
S=[DS[l] for l,i,z in raw]; I=[i for l,i,z in raw]
A=[np.arctan2(z[:,1],z[:,0]) for l,i,z in raw];
# Assemble blocks grouped by equal dimensions.
G=[]; count=m
for lev,d in enumerate(DS):
 ks=np.array([j for j,q in enumerate(S) if q.level==lev],dtype=int); ids=np.array([I[j] for j in ks],dtype=int)
 if not len(ks):continue
 nn=len(ks); row=d.jid[ids]; fac=d.muls[ids]/4; agg=(row + (N+1)*np.arange(nn)[:,None]); sh=nn*(N+1)
 ixJ=(agg*d.n+d.j) if True else 0; ixI=agg*d.n+d.i
 G.append((d,ks,ids,agg.ravel(),fac,ixI.ravel(),ixJ.ravel(),count));count+=nn*d.n
scale_ang=.7
floor=2e-4
Targ=np.r_[obj,qgoal/math.pi**2]

def calc(ys, ps, jac):
 vv=np.zeros(N+1); mat=np.zeros((N+1,count)) if jac else None
 vv[-1]=sum(ys)
 if jac:mat[-1,:m]=np.sqrt(ys)
 for d,ks,ids,agg,fac,xi,xj,offset in G:
  nn=len(ks); ts=np.stack([ps[k] for k in ks]); df=ts[:,d.j]-ts[:,d.i]; a=np.bincount(agg,(np.sin(df)*fac).ravel(),minlength=nn*(N+1)).reshape(nn,N+1)[:,:N]; vv[:N]+=ys[ks]@a
  if jac:
   mat[:N,ks]=(np.sqrt(ys[ks])[:,None]*a).T
   c=(np.cos(df)*fac).ravel(); sh=nn*(N+1)*d.n
   g=(np.bincount(xj,c,minlength=sh)-np.bincount(xi,c,minlength=sh)).reshape(nn,N+1,d.n)[:,:N,:];g*=scale_ang*(ys[ks]/np.sqrt(ys[ks]+floor))[:,None,None];mat[:N,offset:offset+nn*d.n]=np.moveaxis(g,1,0).reshape(N,-1)
 return vv,mat

def exact_atoms(ys, ps):
 ix0=len(rows)
 for (l,ix,zz),ph in zip(raw,ps):
  z=np.array([np.cos(ph),np.sin(ph)]).T;z=np.trunc(z*1e5).astype(np.int32);append(l,ix,z)
 add(H,rows[ix0:]);H.run();sol=H.getSolution();value=export(-np.array(sol.row_dual));print('exact',value,flush=True)
 return value
reg=5.e-6
best=100
for it in range(280):
 v,J=calc(y,A,True);r=Targ-v;sc=np.linalg.norm(r);score=sum(abs(r))
 if it%8==0 or sc<1e-8: print(it,'target',qgoal,'res',sc,'L1',score,'reg',reg,'mass',sum(y)*np.pi**2,flush=True)
 if it%16==0 or sc<1e-8:
  ve=exact_atoms(y,A)
  if ve<6.0598:break
  if sc<1e-8:
   qgoal=min(qgoal-.0005,ve-.0007);Targ[-1]=qgoal/math.pi**2;r=Targ-v;sc=np.linalg.norm(r)
 Gm=J@J.T;lam,U=eigh(Gm,check_finite=False,driver='evd');ur=U.T@r;lam=np.maximum(0,lam)
 for q in range(13):
  s=J.T@(U@(ur/(lam+reg)));sn=(np.sqrt(y)+s[:m]/2);yy=sn**2;ds=[None]*m
  for d,ks,ids,agg,fac,xi,xj,off in G:
   dd=s[off:off+len(ks)*d.n].reshape(len(ks),d.n)*scale_ang/np.sqrt(y[ks]+floor)[:,None]
   for k,inc in zip(ks,dd):ds[k]=inc
  pp=[a+inc for a,inc in zip(A,ds)];vv,_=calc(yy,pp,False);sc2=np.linalg.norm(Targ-vv);ex=np.linalg.norm(ur*reg/(lam+reg));ratio=(sc-sc2)/(sc-ex+1e-30)
  if ratio>.01 and sc2<sc:break
  reg*=4
 else:print('STALLED');break
 y,A=yy,pp
 reg=min(.1,max(1e-12,reg*(.5 if ratio>.80 else (2.5 if ratio<.2 else 1.))))
