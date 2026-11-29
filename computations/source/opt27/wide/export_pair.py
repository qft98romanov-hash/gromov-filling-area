import json,sys,numpy as np,time,shutil
from pathlib import Path
from fractions import Fraction
from exact_pairs import score
HERE=Path(__file__).resolve().parent;R=HERE.parents[1]/'opt26'/'fuse'/'oriented';sys.path.insert(0,str(R));from verify import witness
S=HERE.parent/'bulk';file=sys.argv[1];state=np.load(file);mode=sys.argv[2];dest=Path(sys.argv[3]);dest.mkdir(exist_ok=True,parents=True);T=10**14;v=np.r_[np.rint(state['x']*T/4).astype('int64')*4,0];cs=[];pf=[];meta=[];ws=[];data=[];lbs=[]
for l in range(3):
 f=np.load(S/f'real{l}.npz');n=int(f['n']);g=f['grid'].tolist();ids=f['ids'];den=f['den'];p=np.where(den>0,v[ids]//np.maximum(den,1),0);d=state[f'd{l}'];rr=f['rr'];
 if mode=='static':
  budget=np.load(HERE/'indbudget.npz')[f'b{l}']/10**8 if l<2 else np.ones(len(d))
 else:budget=state[f'cost{l}']
 # proposal was normalized in the score; each stored budget bound scales accordingly.
 budgets=budget*(1+3e-8)+1e-10;di=np.ceil(d*budgets[:,None]*T).astype('int64');cc=di.sum(1);assert np.all(di>0)
 cs.append(cc);pf.append(p);ws.append(f['weight']);meta.append((n,g));data.append((di,rr));lbs.append(np.fromfile(S/f'real{l}.bin','u1').reshape(-1,n));
# score() returns 4 times the result; the first even numerator divides by 2 without rounding.
u4,hit0=score(*meta[0],lbs[0],cs[0],None);assert u4%2==0;u,hit1=score(*meta[1],lbs[1],cs[1],u4//2);upper=max(4*int(cs[2].max()),u);Tu=(upper+3)//4;print('cap',T,Tu,'worst14,28 pairs',hit0,hit1,flush=True)
prev=None
for l,(n,g) in enumerate(meta):
 di,rr=data[l];p=pf[l];w=ws[l];order=np.lexsort(rr.T[::-1]);assert len(set(np.ascontiguousarray(a).tobytes() for a in rr))==len(rr)
 vals=Fraction(sum(int(a)*int(b) for a,b in zip(p,w)),128*n*n*Tu);rec=dict(n=n,grid=g,T=Tu,p=p.tolist(),d=di[order].tolist(),rho=str(vals));
 if prev:rec.update(joint=True,parent=prev,band=2)
 prev=f'coupled-L{l}.json';(dest/prev).write_text(json.dumps(rec,separators=(',',':')));e=p.tolist()
 for a,row in zip(rr,di):assert witness(n,a,e,row.tolist())
 print(n,len(rr),vals,float(vals)*np.pi**2,flush=True)
shutil.copyfile(HERE/'exact_pairs.py',dest/'exact_pairs.py');(dest/'record.json').write_text(json.dumps(dict(bound=str(vals),T=Tu,norm4=upper),indent=2)+'\n')
