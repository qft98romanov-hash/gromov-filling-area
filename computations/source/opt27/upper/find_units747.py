from pathlib import Path
import json
import numpy as np
p=Path(__file__).resolve().parent
unit={}
for l in range(3):
 s=np.load(p.parent/'bulk'/f'fine{l}.npz');n=int(s['n']);rr=s['rr'];ids=s['ids'];dd=s['den'];labels=np.fromfile(p.parent/'bulk'/f'fine{l}.bin','u1').reshape(-1,n);ii,jj=np.triu_indices(n,1);wanted={i:int(x) for i,x in enumerate(ids) if x>=0 and dd[i]==1}
 for begin in range(0,len(rr),170):
  ar=rr[begin:begin+170];unique,first=np.unique(ar,return_index=True)
  for k,ff in zip(unique,first):
   x=wanted.pop(int(k),None)
   if x is None:continue
   pr,edge=divmod(int(ff),len(ii));assert x not in unit;unit[x]=[l,labels[begin+pr].tolist(),int(ii[edge]),int(jj[edge])]
  if not wanted:break
 assert not wanted,wanted
assert set(unit)==set(range(747))
(p/'unit-support747.json').write_text(json.dumps([unit[i] for i in range(747)],separators=(',',':')))
