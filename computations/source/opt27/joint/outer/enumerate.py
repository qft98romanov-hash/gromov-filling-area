import subprocess,concurrent.futures,json,sys
from pathlib import Path
w=Path(__file__).resolve().parent;b=w.parents[1]/'bulk';which=sys.argv[1];cuts=[int(i) for i in which.split('_')];
def run(l):
 n=14*2**l;g=json.loads((b/f'real{l}.grid').read_text());gr=sorted(set(g)|{s*u*2**l for s in (-1,1) for u in cuts});(w/f'g{which}-{l}.json').write_text(json.dumps(gr));log=(w/f'g{which}-{l}.log').open('w');subprocess.run([str(b/'enum'),str(n),str(0 if l==0 else 2),str(w/f'g{which}-{l}.bin'),*map(str,gr)],stderr=log,check=True)
with concurrent.futures.ThreadPoolExecutor(2) as p:list(p.map(run,range(2)))
