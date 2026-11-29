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


for roundid in range(1):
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

 v,J=calc(y,A,True);Gm=J@J.T;rhs=Gm[:N,-1];G0=Gm[:N,:N];ix0=len(rows)
 for eps in (1.e-9,3.e-7):
  ridge=eps/(.01+abs(x0[:-1]))**1.2;gb=G0.copy();gb.flat[::N+1]+=ridge; xx=np.linalg.solve(gb,rhs+ridge*x0[:-1]);xx=np.r_[xx,0.]
  if eps<1e-8: print('stat estim',obj@xx[:-1]*np.pi**2,'range',max(abs(xx)),flush=True)
  for d in DS:
   active=np.arange(d.m);rr=d.rr; w=np.ascontiguousarray(xx[d.ids]*d.mult/4); zz=np.zeros((d.m,d.n,2),dtype='int32'); lib(d.m,d.n,ip(rr),ip(w),None,(1 if eps>1e-8 else 3) if d.level<3 else 30,26,roundid*100+1,ip(zz));a,b=np.moveaxis(zz.astype('int64'),2,0);values=np.sum(w[rr]*(a[:,d.i]*b[:,d.j]-a[:,d.j]*b[:,d.i]),axis=1)/1e10
   print('norm',d.level,values.max(),np.quantile(values,.99),sum(values>1),flush=True)
   target=.995 if roundid%8==0 else 1.00002;sel=np.flatnonzero(values>target)
   sel=sel[np.argsort(values[sel])[-160:]] if len(sel)>160 else sel
   for k in sel:append(d.level,k,zz[k])
   kk=[ix for ix in np.flatnonzero(Y0>1e-12) if rec[ix][0]==d.level];ii=[rec[ix][1] for ix in kk];n0=len(ii)
   if n0==0:continue
   rr0=d.rr[ii].copy(); init=np.ascontiguousarray(np.array([rec[ix][2] for ix in kk],dtype='float64'));out=np.zeros((n0,d.n,2),dtype='int32');lib(n0,d.n,ip(rr0),ip(w),ip(init),1,70,43,ip(out));
   for k,z in zip(kk,out):
    oldz=rec[k][2];ph=np.arctan2(z[:,1],z[:,0]);oo=np.arctan2(oldz[:,1],oldz[:,0]);du=np.angle(np.exp(1j*(ph-oo)));du=np.angle(np.exp(1j*(du-np.angle(np.mean(np.exp(1j*du))))))
    for mag in (.04,1.):
     tt=oo+du*mag; vv=np.trunc(1.e5*np.stack([np.cos(tt),np.sin(tt)],axis=1)).astype('int32');append(d.level,rec[k][1],vv)
 np.save(home/'stationary_candidate.npy',xx)
 add(H,rows[ix0:]);H.run();sol=H.getSolution();ys=-np.array(sol.row_dual);val=export(ys);print('iteration',roundid,'tests',len(rows),'exact',val,flush=True)
 if val<qgoal:break
 if len(rows)>6500:
  keep=np.flatnonzero(ys>1.e-13); last=np.arange(max(ix0,len(rows)-600),len(rows));kk=np.unique(np.r_[keep,last]);rows[:]=[rows[i] for i in kk];rec[:]=[rec[i] for i in kk];seen.clear();seen.update((l,ix,z.tobytes()) for l,ix,z in rec);H=lp();add(H,rows);H.run()
