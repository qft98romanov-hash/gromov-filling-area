from pathlib import Path
import json,sys,numpy as np
root=Path(__file__).resolve().parents[2]/'opt26'/'report';sys.path.insert(0,str(root/'oriented'));from boxes import profiles
for k in range(3):
 z=json.loads((root/f'optimized-L{k}.json').read_text());n=z['n'];g=np.array(z['grid']);_,_,labs=profiles(n,z['grid'],z.get('band'));v=np.load(Path(__file__).with_name(f'levels{n}.npz'));r=[]
 for i,rows in enumerate(labs):
  for l in rows:
   r.append((g[l[0]+1]/(8*n)+.5, i))
 print(n,[(float(d),float(1-max(v['norm'][i] for dd,i in r if dd>=d))) for d in sorted(set(row[0] for row in r))])
