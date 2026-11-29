import hashlib,itertools,json,os,sys,time,subprocess
from fractions import Fraction as F
from pathlib import Path
r=Path(__file__).resolve().parents[2];td=r/'opt27/tang';target=td/'cross_61';target.mkdir(exist_ok=True);caps=r/'opt26/cap';sys.path.insert(0,str(caps));from verify_branch import verify
env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1';seen=set()
bases=[('JE','joint/m4/certE'),('JD','joint/m4/certD'),('JCC','joint/m4/certC'),('M6','bulk/certM6')]
for _ in itertools.count():
 for tag,b in bases:
  p=r/'opt27'/b/'bulk-L2.json'
  if not p.exists():continue
  if tag not in globals():globals()[tag]=(F(json.loads(p.read_text())['rho']),56)
  base,n=globals()[tag]
  for ext in ['a','d','deep','-tree','-deeptree','b']:
   f=td/(tag+ext+'.json')
   if not f.exists():continue
   raw=f.read_bytes();dg=hashlib.sha256(raw).hexdigest()
   if dg in seen:continue
   seen.add(dg)
   try:d=json.loads(raw);c=d['c'];rho=base+F(sum(c)-2*c[0],2*n*d['Q'])
   except Exception:continue
   if rho*(F(314159265358979323846,10**20)**2)<=F(61,10):continue
   print('cross candidate',tag,ext,rho,float(rho)*3.141592653589793**2,flush=True);w=target/'trial.json';w.write_bytes(raw)
   try:
    N,extra,exact=verify(p,w);assert rho==exact
    gram=subprocess.run([sys.executable,str(caps/'check_gram_phase.py'),str(p),str(w)],capture_output=True,env=env,check=True).stdout.decode()
   except Exception as e:
    print('rejected',type(e).__name__,flush=True);continue
   cert=target/'boundary.json';w.rename(cert);(target/'checked.json').write_text(json.dumps({'base':str(p.relative_to(r)),'source':str(f.relative_to(r)),'n':N,'extra':str(extra),'rho':str(rho),'value':float(rho)*3.141592653589793**2,'gram':gram,'sha256':dg},indent=2))
   print('FROZEN PASED',json.loads((target/'checked.json').read_text()),flush=True);sys.exit(0)
 time.sleep(.6)
