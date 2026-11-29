from finite_upper import *
def refine(out,old):
 data=json.loads(Path(old).read_text());saved=np.array(data['offset'])/data['unit'];best=1.;rng=np.random.default_rng(36)
 for t in [.2,.15,.12,.1,.08,.06,.04,.03,.02,.01,.1,.15,.18,.2,.24,.27]:
  a=t*sig;m=1-t-1e-11
  def fun(e):
   p,dp=fg(a+e);q,dq=fg(a-e);return -(p+q)/2,-(dp-dq)/2
  for noise in [0,.003,.07]:
   rs=minimize(fun,np.clip(saved+rng.normal(0,noise,n),-m,m),jac=True,method='L-BFGS-B',bounds=[(-m,m)]*n,options={'ftol':1.e-14,'maxiter':500})
   rho,cert=exact(t,rs.x)
   if float(rho)<best:best=float(rho);saved=np.array(rs.x);Path(out).write_text(json.dumps(cert,separators=(',',':')));print(t,best*np.pi**2,flush=True)
refine(*sys.argv[1:])
