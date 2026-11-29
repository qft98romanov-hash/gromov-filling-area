"""Continue saved rational phase trees from the first as-yet-uncovered generation."""
import json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tree import solve
r=Path(__file__).resolve().parent;dest=r/'phase-tree';file=dest/'trees.json'
def main():
 trees=json.loads(file.read_text());front=[]
 for i,tab in enumerate(trees):
  splits={tuple(s['path']):s['pair'] for s in tab['splits']};leaves={tuple(s['path']) for s in tab['leaves']}
  def visit(path,cs):
   if tuple(path) in splits:
    pair=splits[tuple(path)]
    for j in range(8):visit(path+[j],cs+[(*pair,j)])
   elif tuple(path) not in leaves:front.append((i,path,cs))
  visit([],[])
 t=time.monotonic()
 print('initial',len(front),'cases',sorted({c for c,_,_ in front}),flush=True)
 with ProcessPoolExecutor(5) as pool:
  for _ in range(8):
   if not front:print('COMPLETE',flush=True);return
   if len(front)>12000:print('cap',len(front),flush=True);return
   nex=[];worst=0.
   for idx,((case,path,cs),val,leaf,pair) in enumerate(pool.map(solve,front,chunksize=2),1):
    worst=max(worst,val)
    if leaf:trees[case]['leaves'].append(leaf)
    else:
     trees[case]['splits'].append({'path':path,'pair':pair});nex.extend((case,path+[sec],cs+[(*pair,sec)]) for sec in range(8))
    if idx%500==0:
     print(len(path),idx,'of',len(front),'next',len(nex),'sec',round(time.monotonic()-t),flush=True)
   tmp=file.with_suffix('.next');tmp.write_text(json.dumps(trees,separators=(',',':')));tmp.replace(file);print('finished',len(front),'next',len(nex),'worst',worst,'sec',round(time.monotonic()-t),flush=True);front=nex
if __name__=='__main__':main()
