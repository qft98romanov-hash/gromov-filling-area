from solve import *
from scipy.linalg import eigh
import itertools
qgoal=float(sys.argv[2]); rng=np.random.default_rng(1)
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


for roundid in range(40):
 sol=H.getSolution();Y0=-np.array(sol.row_dual)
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

 v,J=calc(y,A,True);J0=J[:-1];rhs=np.r_[obj, min(qgoal, sum(y)*np.pi**2-.00035)/np.pi**2]-v
 Gm=J@J.T;lam,U=eigh(Gm,check_finite=False,driver='evd');lam=np.maximum(lam,0)
 ix0=len(rows)
 for regg in (3.e-8,3.e-6):
  theta=U@((U.T@rhs)/(regg+lam));s=J.T@theta
  for d,ks,ids,agg,fac,xi,xj,off in G:
   part=s[off:off+len(ks)*d.n].reshape(len(ks),d.n)*scale_ang/np.sqrt(y[ks])[:,None];part-=np.mean(part,axis=1)[:,None];sz=np.maximum(1e-12,np.max(abs(part),axis=1));
   for kk,j in enumerate(ks):
    l,ix,zz=raw[j];oldang=A[j];delta=part[kk]
    for mag in (.008,.04,.18):
     ang=oldang+delta*min(2.,mag/sz[kk]);zz=np.trunc(1.e5*np.stack((np.cos(ang),np.sin(ang)),axis=1)).astype('int32');append(l,ix,zz)
 add(H,rows[ix0:]);H.run();sol=H.getSolution();ys=-np.array(sol.row_dual);val=export(ys);print('iteration',roundid,'tests',len(rows),'exact',val,flush=True)
 if val<qgoal:break
 # Drop rows outside optimal support, keeping the last iteration for stability.
 if len(rows)>5000:
  keep=np.flatnonzero(ys>1.e-13); last=np.arange(max(ix0,len(rows)-400),len(rows));kk=np.unique(np.r_[keep,last]);rows[:]=[rows[i] for i in kk];rec[:]=[rec[i] for i in kk];seen.clear();seen.update((l,ix,z.tobytes()) for l,ix,z in rec);H=lp();add(H,rows);H.run()
