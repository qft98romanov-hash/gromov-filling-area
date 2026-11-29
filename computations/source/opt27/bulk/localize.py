from pathlib import Path
import numpy as np,json,sys
name='local';old='real';b=2;g=json.loads(Path('localized2.grid').read_text());pg=json.loads(Path('real0.grid').read_text());labs=np.fromfile('real0.bin','u1').reshape(-1,14);# canonical labels minimal at coordinate0, restrict interior open bins
keep=np.array(pg)[labs[:,0]]>=-56+8*b
inner=labs[keep];mp=np.searchsorted(g,(np.array(pg[1:])+pg[:-1])*.5,side='right')-1;coarse=mp[inner].astype('u1');outer=np.fromfile('localized2.bin','u1').reshape(-1,14);nl=len(outer);labs=np.vstack([outer,coarse]);labs.tofile(name+'0.bin');Path(name+'0.grid').write_text(json.dumps(g));print('extra',len(outer),len(coarse))
for l in (1,2):
 for ext in ('grid','bin'):
  path=Path(f'{name}{l}.{ext}');path.symlink_to(f'real{l}.{ext}') if not path.exists() else None
s=Path('prep.py').read_text().replace("else:ids=np.full(len(keys),-1);den=np.zeros(len(keys),dtype=int);new=list(range(len(keys)))",'''else:
  cg=json.loads(Path('real0.grid').read_text());sub=np.searchsorted(cg,(np.array(g[1:])+g[:-1])*.5)-1;groups=[]
  for k,u,v in keys:
   ext=min(g[u],g[v]) < -4*n+16 or max(g[u+1],g[v+1]) > 4*n-16
   groups.append((1,k,u,v) if ext else (0,*key(n,k,sub[u],sub[v],len(cg)-1)))
  distinct=sorted(set(groups));lookupids={v:i for i,v in enumerate(distinct)};ids=np.array([lookupids[v] for v in groups]);den=np.ones(len(ids),dtype=int);new=[];off=len(distinct)
''');Path('prep_local.py').write_text(s)
