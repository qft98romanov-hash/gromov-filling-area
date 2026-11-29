from pathlib import Path
import numpy as np
code=Path('../joint/qp.py').read_text();start=code.index("seed=np.load(");end=code.index('d=dlist[-1];o=',start)
new='''db=here/'newsrc'; nv=356; dlist=[]; ref=np.zeros(nv); dsref=[]
for i in range(3):
 s=np.load(db/f'data{i}.npz');d=SimpleNamespace(**{k:s[k] for k in s});d.n=int(d.n);d.m=len(d.rr);d.j,d.k=np.triu_indices(d.n,1);d.dg=np.arange(d.n);d.r=np.arange(d.m);d.level=i;d.ids[d.ids<0]=nv;d.mult=1./np.maximum(d.den,1);d.mult[d.den==0]=0;d.cols=d.ids[d.rr];d.mults=d.mult[d.rr];d.dn=d.diag.copy();d.dn/=d.dn.sum(1)[:,None];sel=(d.den==1);ref[d.ids[sel]]=d.original[sel]; dlist.append(d)
seed={'x':ref.copy()}
if os.getenv('SEED'):
 seed=np.load(os.environ['SEED']);
 for iii,d in enumerate(dlist): d.dn=seed[f'd{iii}'].copy()
'''
code=code[:start]+new+code[end:];code=code.replace("here.parents[1]/'opt26'/'fuse'", "here.parents[1]/'opt26'/'fuse'")
code=code.replace("for fname in ['deliverable/upper312.json'", "oldrows=np.load(root/'data1.npz')['rr'];newrows={v.tobytes():j for j,v in enumerate(dlist[1].rr)};rewrite=[newrows[v.tobytes()] for v in oldrows]\nfor fname in ['deliverable/upper312.json'")
code=code.replace('d=dlist[i];v=np.array(v)/1e5;', 'd=dlist[i];k=rewrite[k] if i==1 else k;v=np.array(v)/1e5;')
code=code.replace("np.savez(here/(os.getenv('OUT','candidate')+'.npz'),**out)","tmp=here/(os.getenv('OUT','candidate')+'.tmp.npz');np.savez(tmp,**out);tmp.replace(here/(os.getenv('OUT','candidate')+'.npz'))")
Path('allqp.py').write_text(code)
