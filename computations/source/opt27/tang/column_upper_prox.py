"""Generate and certify upper bounds for a constant cap column at fixed bulk coefficients."""
import bisect,json,math,sys
from fractions import Fraction
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.optimize import linprog,minimize
from verify_double import get_boundary

def check(basefile,out):
 z,edges=get_boundary(basefile)
 n,T=z['n'],z['T'];data=json.loads(Path(out).read_text());sc=data['scale'];Q=data['weightscale'];sig=[-1]+[1]*(n-1);v=[0]*n;decl=0;sumweights=0
 for wt,x in data['tests']:
  assert 0<wt and len(x)==n and isinstance(wt,int) and all(type(y)==int and abs(y)<=sc for y in x)
  row=[0]*n
  for (i,j),a in zip(combinations(range(n),2),edges):
   row[i]-=a*x[j];row[j]+=a*x[i]
  num=sum(abs(a)*math.isqrt(sc*sc-b*b) for a,b in zip(row,x))
  decl+=wt*num;sumweights+=wt
  for i in range(n):v[i]+=wt*x[i]
 residual=sum(abs(a*Q*sc-b) for a,b in zip(sig,v))
 # Residual uses independent unit basis tests. Their action is nonnegative, so an absolute value <= 1.
 rho=Fraction(z['rho']);action=Fraction(decl,Q*T*sc**2)
 assert rho>=action/(2*n)
 gain=Fraction(sumweights,Q)-action+Fraction(residual,Q*sc)
 return gain,rho+gain/(2*n)

def run(f,seed,out,known):
 z,eg=get_boundary(f);n=z['n'];W=np.zeros((n,n));ia,ib=np.triu_indices(n,1);W[ia,ib]=np.array(eg)/z['T'];W-=W.T.copy();sg=np.r_[-1.,np.ones(n-1)];rng=np.random.default_rng(75498);X=[];A=[];S=[];base=float(Fraction(z['rho']));rescale=10**12
 def add(x):
  y=np.sqrt(np.maximum(1-x*x,0));bx=W@x;act=abs(bx)@y
  X.extend([x,-x]);A.extend([act,act])
 def local(c,s):
  def fun(theta):
   x=np.cos(theta);y=np.sin(theta);v=W@y;u=W@x
   return -(x@(c+v)),y*(c+v)+x*u
  sol=minimize(fun,s,jac=True,method='L-BFGS-B',options={'maxiter':230,'ftol':5e-14});return sol.x,-sol.fun
 for row in np.eye(n):add(row)
 if seed is not None:
  dat=json.loads(Path(seed).read_text())
  if 't_num' in dat:
   t=dat['t_num']/dat['unit'];off=np.array(dat['offset'])/dat['unit']
   for side in [-1,1]:add(t*sg+side*off)
 c=np.zeros(n);best=np.inf;active=np.asarray([]);bestfloat=0
 cc=json.loads(Path(known).read_text()); cstar=np.array(cc['c'])/cc['Q'];c=cstar.copy();rad=.0015;center=cstar.copy();
 for it in range(302):
  if not S or it%16==0:starts=[rng.uniform(0,2*np.pi,n) for j in range(12)]
  else:starts=[rng.uniform(0,2*np.pi,n) for j in range(2)]
  if S:
   starts.extend([S[i]+rng.normal(0,.04,n) for i in rng.choice(len(S),min(len(S),8),replace=False)])
   starts.extend([S[-1],S[-2],S[-1]+np.pi])
  samples=[local(c,s) for s in starts];samples.sort(key=lambda z:-z[1])
  S.extend(z[0] for z in samples[:6]);S=S[-56:]
  for theta,val in samples[:7]:
   add(np.cos(theta));add(np.cos(theta+np.pi/2))
  if it%6==0:
   for a in np.linspace(0,np.pi,13,endpoint=False):add(np.cos(samples[0][0]+a))
  if it%12==11 and len(X)>1600:
   # Drop rarely relevant constraints while keeping a bounded simplex.
   xx=np.array(X);vv=xx@c+np.array(A); good=np.where(vv>np.sort(vv)[-600]-.001)[0];good=np.unique(np.r_[np.arange(2*n+2),good]);X=list(xx[good]);A=list(np.array(A)[good])
  xx=np.array(X);aa=np.array(A);lp=linprog(-sg,A_ub=xx,b_ub=1-aa,bounds=(None,None),method='highs');assert lp.success,lp.message
  v=sg@lp.x;score=(base+v/(2*n))*np.pi**2;alpha=.55 if it%9 else .8
  rlp=linprog(-sg,A_ub=xx,b_ub=1-aa,bounds=list(zip(center-rad,center+rad)),method='highs')
  if rlp.success:c=c*(1-alpha)+alpha*rlp.x
  else: c=c*.8+cstar*.2
  if it%6==0 and rlp.success:
   drift=np.max(np.abs(c-center))
   if drift > rad*.2:center=.7*center+.3*c
  if it%20==19:rad=min(.015,1.15*rad)
  wt=-lp.ineqlin.marginals
  if v<best:
   best=v;tests=[[int(round(w*rescale)),np.rint(np.clip(x,-1,1)*rescale).astype('int64').tolist()] for w,x in zip(wt,xx) if round(w*rescale)>0]
   path=Path(str(out)+'.tmp');path.write_text(json.dumps({'scale':rescale,'weightscale':rescale,'tests':tests},separators=(',',':')))
   gain,upper=check(f,path)
   if it==0 or upper<bestfloat:
    path.replace(out);bestfloat=upper;print('exact',it,len(tests),float(upper)*np.pi**2,flush=True)
  if it%8==0:print('search',it,score,len(X),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='check':
  g,r=check(*sys.argv[2:]);print(g,r,float(r)*np.pi**2)
 else:run(*sys.argv[1:])
