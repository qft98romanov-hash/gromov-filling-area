from finite_upper import *
def improve(path,out):
 z=json.loads(Path(path).read_text()); t=z['t_num']/z['unit'];xx=np.r_[np.array(z['offset'])/(z['unit']*(1-t)),t];best0=float('inf')
 def fun(ut):
  u,t=ut[:-1],ut[-1];a=t*sig;e=(1-t)*u;vp,dp=fg(a+e);vm,dm=fg(a-e);value=(1-(vp+vm)/2)/t
  return value,np.r_[-.5*(1-t)*(dp-dm)/t,(-.5*(dp@(sig-u)+dm@(sig+u))-value)/t]
 b=.999999999;bounds=[(-b,b)]*n+[(.008,.35)];rng=np.random.default_rng(281);xx[:-1]=np.clip(xx[:-1],-b,b)
 for sd in [0,0,.002,.005,.05,0,.0004,.01,.03]:
  seed=xx.copy();seed[:-1]=np.clip(seed[:-1]+rng.normal(0,sd,n),-b,b)
  res=minimize(fun,seed,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':1400,'ftol':2e-15,'gtol':1e-9})
  u,t=res.x[:-1],res.x[-1];rho,data=exact(t,(1-t)*u)
  if float(rho)<best0:
   best0=float(rho);xx=res.x;Path(out).write_text(json.dumps(data,separators=(',',':')));print('better',t,best0*np.pi**2,flush=True)
improve(*sys.argv[1:])
