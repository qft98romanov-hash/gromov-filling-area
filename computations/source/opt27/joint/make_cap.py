from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'faster.py').read_text().replace('nv=312; dlist=[]','nv=368; dlist=[]').replace('x=seed[\'x\'].copy();prior=', '''
import bisect
sys.path.insert(0,str(root/'oriented'));from weights import geometric_weights,key
spec=json.loads((root/'oriented'/'joint_fixed-L2.json').read_text());g=spec['grid'];n=56;labs=[bisect.bisect_right(g,4*n-abs(8*i-4))-1 for i in range(n)];keys={k:i for i,k in enumerate(sorted(geometric_weights(n,g)[0]))}
pairs=list(zip(*np.triu_indices(57,1)));ids=[];mult=[]
for a,b in pairs:
 if b==n:ids.append(312+a);mult.append(1.)
 else:
  v=keys[key(n,b-a,labs[a],labs[b],len(g)-1)];ids.append(d.ids[v]);mult.append(d.mult[v])
q=SimpleNamespace(n=57,level=3,m=1);q.ids=np.array(ids);q.mult=np.asarray(mult);q.j,q.k=np.triu_indices(q.n,1);q.dg=np.arange(q.n);q.rr=np.arange(len(ids))[None,:];q.cols=q.ids[q.rr];q.mults=q.mult[q.rr];q.dn=np.full((1,q.n),1/q.n);dlist.append(q)
sg=np.ones(56);sg[0]=-1;obj[312:]=-sg*np.pi**2/112
x=np.r_[seed['x'][:312],np.zeros(56)];prior=''').replace('d.dn=seed[f\'d{i}\'].copy()', 'd.dn=seed[f\'d{i}\'].copy()').replace("inds=np.flatnonzero(score>target)","inds=np.flatnonzero(score>target) if d.level<3 else np.array([0])").replace("root/'primal3_candidate.npz'","root/'primal3_candidate.npz'")
(p/'fitcap.py').write_text(s)
