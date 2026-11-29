import json,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;bin=here.parent/'bulk'/'enum'
for tag,grid in [('a',[0,16,32,40,48,52,56,60,64]),('b',[0,8,16,24,32,40,44,48,52,56,60,64]),('c',[0,12,24,32,40,48,52,56,60,64]),('d',[0,8,16,24,32,40,44,48,52,54,56,58,60,62,64])]:
 g=sorted(set(grid)|{-i for i in grid})
 for l in [0,1,2]:
  n=16*2**l
  if l:g=sorted({2*i for i in g}|{-4*n+8,4*n-8,-4*n+16,4*n-16})
  (here/f'{tag}{l}.grid').write_text(json.dumps(g));s=subprocess.run([str(bin),str(n),str(0 if l==0 else 2),str(here/f'{tag}{l}.bin'),*map(str,g)],capture_output=True);print(tag,l,s.stdout,s.stderr,flush=True)
