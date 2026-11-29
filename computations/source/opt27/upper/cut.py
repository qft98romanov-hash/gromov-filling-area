from solve import *
rng=np.random.default_rng(85); target=float(sys.argv[2]);EPS=0.0005
from scipy.optimize import minimize

def oracle(x,items,count,starts=2):
 d,indices=items; ix=np.asarray(indices,dtype='int32');m=len(ix);rr=d.rr[ix].copy();wn=np.ascontiguousarray(x[d.ids]*d.mult/4,dtype='double');ans=np.zeros((m,d.n,2),dtype='int32');lib(m,d.n,ip(rr),ip(wn),None,starts,28,123+count,ip(ans));a,b=np.moveaxis(ans.astype('int64'),2,0);det=a[:,d.i]*b[:,d.j]-a[:,d.j]*b[:,d.i];v=np.sum(wn[rr]*det,axis=1)/1e10;return v,ans

def trust(scale,lim):
 HH=lp();add(HH,rows); idx=np.arange(N,dtype='int32');HH.changeColsCost(N,idx,np.zeros(N));HH.addCol(1.,0,1e5,0,np.array([],dtype=np.int32),np.array([],float));
 for j,v in enumerate(lim):
  for si in (1.,-1.):HH.addRow(-np.inf,si*scale[j],2,np.array([j,N],dtype='int32'),np.array([si,-v]))
 HH.addRow(target/math.pi**2,np.inf,N,idx,obj);return HH
lim=.0009+.04*abs(x0[:-1]);lim[312:]=.0015
base=x0.copy(); g=trust(x0,lim);best=7; g.run(); xc=x0.copy();xc[:-1]=g.getSolution().col_value[:-1]
for it in range(95):
 ix0=len(rows);sc=0;sol=H.getSolution();ys=np.array(sol.row_dual);act=defaultdict(set)
 for k in np.flatnonzero(ys< -1e-10):act[rec[k][0]].add(rec[k][1]);
 for d in DS:
  actv=np.array(sorted(act[d.level]),dtype=int);active= np.arange(d.m) if it%6==0 or d.level==3 else np.unique(np.r_[actv,rng.choice(d.m,min(40,d.m),replace=False)])
  val,zz=oracle(xc,(d,active),it,3 if d.level!=3 else 35);sc=max(val.max(),sc)
  ix=np.flatnonzero(val>1.0- (.002 if it%9==0 else 3e-6));
  if len(ix)>240:ix=ix[np.argsort(val[ix])[-240:]]
  for k in ix:append(d.level,active[k],zz[k])
 # Optimize & add the currently active test phase itself, especially the cap.
 inds=np.flatnonzero(ys< -1e-8);
 for l,d in enumerate(DS):
  ks=[k for k in inds if rec[k][0]==l];ii=[rec[k][1] for k in ks];m=len(ii)
  if not m:continue
  rr=d.rr[ii].copy();w=np.ascontiguousarray(xc[d.ids]*d.mult/4);v=np.ascontiguousarray(np.array([rec[k][2] for k in ks],dtype='double'));uv=np.zeros((m,d.n,2),dtype='int32');lib(m,d.n,ip(rr),ip(w),ip(v),1,40,it,ip(uv))
  for k,zz in zip(ks,uv):
   ll,jj,oldz=rec[k]; ph=np.arctan2(zz[:,1],zz[:,0]);a=np.arctan2(oldz[:,1],oldz[:,0]);motion=np.angle(np.exp(1j*(ph-a)));motion-=np.angle(np.mean(np.exp(1j*motion)));motion=np.angle(np.exp(1j*motion));
   for mag in ([1.,.2] if it%2 else [1.,.06]):
    alpha=mag if mag==1 else min(1.,mag/(1e-12+max(abs(motion))));tt=a+alpha*motion;z=np.trunc(1e5*np.stack((np.cos(tt),np.sin(tt)),axis=1)).astype('int32');append(ll,jj,z)
 add(H,rows[ix0:]);add(g,rows[ix0:]);H.run();sol=H.getSolution();upper=export(-np.array(sol.row_dual));g.run();s=g.getSolution();print(it,len(rows),'upper',upper,'trust',s.col_value[-1],'norm',sc,flush=True)
 if upper<6.05985:break
 if it%9==7:
  raw=np.array(sol.col_value);xc[:-1]=.04*raw+.96*x0[:-1]
 else:xc[:-1]=s.col_value[:-1]
 if len(rows)>6500:
  y=-np.array(sol.row_dual);yv=-np.array(s.row_dual[:len(rows)]); keep=np.unique(np.r_[np.flatnonzero((y>1e-12)|(yv>1e-12)),np.arange(max(ix0, len(rows)-300),len(rows))]); rows[:]=[rows[i] for i in keep];rec[:]=[rec[i] for i in keep];seen.clear();seen.update((l,ix,z.tobytes()) for l,ix,z in rec); H=lp();add(H,rows);H.run();g=trust(x0,lim);g.run()
