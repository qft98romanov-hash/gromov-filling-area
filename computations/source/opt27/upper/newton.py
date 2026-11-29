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
   g=(np.bincount(xj,c,minlength=sh)-np.bincount(xi,c,minlength=sh)).reshape(nn,N+1,d.n)[:,:N,:];g*=scale_ang*np.sqrt(ys[ks])[:,None,None];mat[:N,offset:offset+nn*d.n]=np.moveaxis(g,1,0).reshape(N,-1)
 return vv,mat

def exact_atoms(ys, ps):
 ix0=len(rows)
 for (l,ix,zz),ph in zip(raw,ps):
  z=np.array([np.cos(ph),np.sin(ph)]).T;z=np.trunc(z*1e5).astype(np.int32);append(l,ix,z)
 add(H,rows[ix0:]);H.run();sol=H.getSolution();value=export(-np.array(sol.row_dual));print('exact',value,flush=True)
 return value
reg=2e-10
for it in range(240):
 v,J=calc(y,A,True); r=Targ-v
 score=np.sum(abs(r[:-1]))+abs(r[-1]);print(it,'goal',qgoal,'err',np.max(abs(r)),np.linalg.norm(r),score,'mass',sum(y)*math.pi**2,flush=True)
 if it in (2,5,10,20) or (it and it%20==0) or score<1.e-9:
  vexact=exact_atoms(y,A)
  if vexact<5.999:break
  if score<2.e-8:
   qgoal=min(qgoal-.001,vexact-.002);Targ[-1]=qgoal/math.pi**2;continue
 base=np.linalg.norm(r)
 Gm=J@J.T
 lam,U=eigh(Gm,check_finite=False,driver='evd');lam=np.maximum(lam,0); s=J.T@(U@( (U.T@r)/(reg+lam)))
 dy=s[:m]*np.sqrt(y); ds=[None]*m
 for d,ks,ids,agg,fac,xi,xj,off in G:
  part=s[off:off+len(ks)*d.n].reshape(len(ks),d.n)*scale_ang / np.sqrt(y[ks])[:,None]
  for k,ap in zip(ks,part):ds[k]=ap
 alpha=min(1.,.3/(1e-16+max(np.max(abs(t)) for t in ds)),.3/(1e-16+np.max(abs(dy)/y)))
 # Avoid a single negligible row setting step of all others.
 alpha=max(alpha,.125)
 for j in range(12):
  yy=y*np.exp(np.clip(alpha*dy/y,-.6,.6)); pp=[a+np.clip(alpha*t,-.65,.65) for a,t in zip(A,ds)]; nv,_=calc(yy,pp,False)
  if np.linalg.norm(nv-Targ)<base:break
  alpha*=.5
 else:
  reg=max(1e-12,reg*10); continue
 y,A=yy,pp
 if alpha>.3: reg=max(1e-12,.75*reg)
 elif alpha<.01:reg=min(1e-3,reg*1.5)
 if it%5==0:print('alpha',alpha,'reg',reg,'rank',sum(lam>1e-10),flush=True)
