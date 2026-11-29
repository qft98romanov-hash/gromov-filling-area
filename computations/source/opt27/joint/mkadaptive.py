from pathlib import Path
root=Path(__file__).parent
s=(root/'highspace.py').read_text()
a=s.index('V=[]');b=s.index("print('basis'",a)
s=s[:a]+'''# Real supporting hyperplanes from independent two-dimensional phase optimizations.
import json
reported=[];weights=[];sels=[set() for d in ds]
for pf in sorted((wk/'upper').glob('*-upper.json')):
 if pf.stem.startswith('fullcap'):continue
 spec=json.loads(pf.read_text());rels=spec.get('rows',[])
 if len(rels)<300 or len(rels[0])!=5:continue
 for lev,idx,lab,z,du in rels:
  d=ds[lev];q=np.asarray(z,dtype=float)/1e5;det=q[d.j,0]*q[d.k,1]-q[d.k,0]*q[d.j,1];rr=d.rr[idx];A=np.bincount(d.ids[rr],d.mult[rr]*det,minlength=nv+1)[:-1];yy=A@x0
  if yy>.991:reported.append(A);weights.append(float(du)/1e11);sels[lev].add(idx)
reported=np.stack(reported);weights=np.array(weights);ls=np.argsort(reported@x0)[-1300:];lk=np.argsort(weights)[-350:];take=np.union1d(ls,lk);import scipy.linalg as la
import scipy.sparse as sp
cov=reported.T@(reported*(weights/weights.sum())[:,None]);dz=np.maximum(np.diag(cov),.005)**.35;cov=cov/dz[:,None]/dz[None,:];_,ort=la.eigh(cov);U=ort[:,:,None] if False else ort;U=U/dz[:,None];U=U/np.maximum(1e-12,np.linalg.norm(U,axis=0))[None,:];keep=420
# The complement of the largest support modes offers action-preserving perturbations.
if keep<nv:U=np.column_stack([U[:,-(keep//2):],U[:,(nv-keep)//2:(nv-keep)//2+keep//2]])
V=[]
for vv in list(U.T)[::2]:V.append(vv)
for y in trials:
 for gr in adj:
  for ks in gr:
   v=np.zeros(nv);v[ks]=y[ks]-x0[ks];nrm=np.linalg.norm(v)
   if nrm>1e-7:V.append(v/nrm)
V.append(x0/np.linalg.norm(x0));U,sig,_=la.svd(np.stack(V,axis=1),full_matrices=False);U=U[:,sig>8e-4];dim=U.shape[1];o=U.T@obj
''' + s[b:]
s=s.replace('cuts=[];bs=[];', 'cuts=[reported[take]@U];bs=[1-reported[take]@x0];')
s=s.replace('ids[ix]])','ids[ix],np.fromiter(sels[d.level],int)])');s=s.replace('maxopt=260 if full else 135','maxopt=200 if full else 105');s=s.replace('sel[-maxopt*3//4:]','sel[-maxopt*3//4:]');s=s.replace('.25 if (it+1)%freq==0 else .7','.46 if (it+1)%freq==0 else .65').replace('.75 if (it+1)%freq==0 else .3','.54 if (it+1)%freq==0 else .35');s=s.replace("print('basis'","print(len(reported),'prior active planes','basis'");(root/'adaptive.py').write_text(s)
