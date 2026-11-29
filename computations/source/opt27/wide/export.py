import sys,json,shutil,bisect,numpy as np,hashlib
from fractions import Fraction
from pathlib import Path
BASE=Path('../../opt26/fuse').resolve(); SOURCE=Path('../../opt26/report').resolve();sys.path.insert(0,str(BASE/'oriented'));from geom import profiles,levels
from weights import key,geometric_weights
from verify import verify
bs=[int(sys.argv[1]),int(sys.argv[2])]; tag=sys.argv[3];a=np.load(f'candidate-{tag}.npz');out=Path(sys.argv[4]);out.mkdir(exist_ok=True,parents=True);src=BASE/'verified-primal-final';T=10**14
freeze=sys.argv[5]=='freeze'; center=np.array(a['raw']);original=src/'optimized-L0.json'
if freeze:
 # Find the longest feasible interpolation via eig(full) on both levels; ensure a positive eigen margin for integer rounding.
 nvar=len(center);n0=0;families=[]
 for lev,(n,b) in enumerate(zip([28,56],bs),1):
  z=json.loads((src/f'optimized-L{lev}.json').read_text());p0=np.array(z['p'])/T;d=a[f'd{lev}'];pr=json.loads((src/f'optimized-L{lev-1}.json').read_text());w,pp,inh,new=levels(pr,n,z['grid'],b);rr=np.asarray(pp,dtype=np.int16);delta=p0.copy()*0
  delta[new]=center[n0:n0+len(new)];n0+=len(new)
  if lev>1:
   for i,j in inh:delta[i]=0 if j is None else deltaold[j]*.5
  deltaold=delta;j,k=np.triu_indices(n,1);families.append((rr,p0,delta,d,j,k))
 def gap(t):
  mx=0
  for rr,p,v,d,j,k in families:
   n=d.shape[1];w=p+t*v
   for start in range(0,len(rr),512):
    r=rr[start:start+512];q=1/np.sqrt(d[start:start+512]);H=np.zeros((len(r),n,n),dtype=complex);H[:,j,k]=.5j*w[r]*q[:,j]*q[:,k];H+=H.conj().transpose(0,2,1);mx=max(mx,-np.linalg.eigvalsh(H)[:,0].min());
  return mx
 lo=0;hi=1
 for rep in range(14):
  t=hi if rep==0 else (lo+hi)/2;norm=gap(t)
  if norm<1-5e-9:
   lo=t
   if t==1:break
  else:hi=t
 alpha=lo;scale=1
else:alpha=1;scale=(1-1e-8)/float(a['norm'])
shutil.copyfile(original,out/'optimized-L0.json');n0=0
if not freeze:
 z=json.loads(original.read_text());v=np.array(z['p'],dtype='int64');z['p']=(4*np.rint(scale*v/4).astype('int64')).tolist();w=profiles(14,z['grid'])[1];z['rho']=str(Fraction(sum(x*y for x,y in zip(w,z['p'])),128*14**2*T));(out/'optimized-L0.json').write_text(json.dumps(z,separators=(',',':')))
for lev,(n,b) in enumerate(zip([28,56],bs),1):
 z=json.loads((src/f'optimized-L{lev}.json').read_text());par=json.loads((out/f'optimized-L{lev-1}.json').read_text());ww,rr,inh,new=levels(par,n,z['grid'],b);v=np.array(z['p'],dtype='int64');v[new]=(v[new]+4*np.rint(alpha*center[n0:n0+len(new)]*T/4).astype('int64')) if freeze else 4*np.rint(scale*(v[new]+alpha*center[n0:n0+len(new)]*T)/4).astype('int64');n0+=len(new)
 for i,j in inh:
  if j is not None: assert par['p'][j]%2==0
  v[i]=0 if j is None else par['p'][j]//2
 if freeze and lev==2:
  grid=z['grid'];codes={k:i for i,k in enumerate(sorted(geometric_weights(n,grid)[0]))};labels=[bisect.bisect_right(grid,4*n-abs(8*i-4))-1 for i in range(n)];j,k=np.triu_indices(n,1);xx=[codes[key(n,int(t-s),labels[s],labels[t],len(grid)-1)] for s,t in zip(j,k)];assert np.array_equal(v[xx],np.asarray(z['p'])[xx]);print('same cap matrix',flush=True)
 d=np.floor(a[f'd{lev}']*T).astype('int64');assert (d.sum(axis=1)<=T).all();z.update(p=v.tolist(),d=d.tolist(),band=b,rho=str(Fraction(sum(q*int(x) for q,x in zip(ww,v)),128*n*n*T)));(out/f'optimized-L{lev}.json').write_text(json.dumps(z,separators=(',',':')))
print('alpha scale',alpha,scale,flush=True);rho=verify(out/'optimized-L2.json')
if freeze:
 for name in ['lower_cap.json','ancestor.json']:
  shutil.copyfile(SOURCE/name,out/name)
 rs=json.loads((SOURCE/'results.json').read_text());plus=rho+Fraction(rs['cap_gain'])+Fraction(rs['ancestor_gain']);benefit=plus-Fraction(rs['lower']);print('Cap augmented area',str(plus),float(plus)*np.pi**2,'improvement',float(benefit)*np.pi**2,flush=True);(out/'results.json').write_text(json.dumps({'base':str(rho),'lower':str(plus),'extra':str(benefit),'old':rs['lower']},indent=2))
