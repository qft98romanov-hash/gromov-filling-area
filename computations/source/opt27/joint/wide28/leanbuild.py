from pathlib import Path
r=Path(__file__).resolve().parent;s=(r/'primal.py').read_text();a=s.index('D=[];boot=');b=s.index('best=0;bestx=',a)
s=s[:a]+'''from zipfile import ZipFile
from tempfile import TemporaryDirectory
from shutil import copyfileobj
mem=TemporaryDirectory();cache=Path(mem.name);seedfile=Path(sys.argv[1]);D=[];nv=0
for l in range(3):
 f=np.load(src/f'twenty{l}.npz');
 with ZipFile(src/f'twenty{l}.npz') as z:
  name=src/f'rows{l}.npy'
  if not name.exists():
   with z.open('rr.npy') as u, name.open('wb') as v:copyfileobj(u,v,1024*1024)
 with ZipFile(seedfile) as z:
  path=cache/f'd{l}.npy'
  with z.open(f'd{l}.npy') as u,path.open('wb') as v:copyfileobj(u,v,1024*1024)
 d=SimpleNamespace(l=l,n=int(f['n']),rr=np.load(name,mmap_mode='r'),ids=f['ids'],den=f['den'],wg=f['weight'],d=np.load(path,mmap_mode='r+'),grid=f['grid']);d.m=len(d.rr);d.j,d.k=np.triu_indices(d.n,1);d.active=np.arange(0,d.m,max(1,d.m//500));d.mult=np.where(d.den,1/np.maximum(d.den,1),0);nv=max(nv,d.ids.max()+1);D.append(d)
for d in D:d.ids[d.ids<0]=nv
x=np.load(seedfile)['x'].copy();d=D[-1];obj=np.bincount(d.ids,d.wg*d.mult,minlength=nv+1)[:-1]*np.pi**2/(128*d.n*d.n)
''' +s[b:];s=s.replace("if full and it and proposal is not None:x=proposal.copy()", "if full and it and proposal is not None:x=bestx+(.2 if it<21 else .38)*(proposal-bestx)");s=s.replace('if not full:np.savez(r/(tag+\'-trial.npz\'),x=x,**{f\'d{d.l}\':d.d for d in D})',"if not full:np.savez(r/(tag+'-raw.npz'),x=x)");s=s.replace('4200 if it==0 else 260','2200 if it==0 else 220').replace('1800 if it==0 else 150','1250 if it==0 else 135').replace('1600 if it==0 else 90','900 if it==0 else 85');s=s.replace('range(60)','range(42)');s=s.replace('    s=np.load', '    s=np.load');s=s.replace("print(it,full,round(best,9)","print(it,full,round(best,9)");(r/'leanwide.py').write_text(s)
