from pathlib import Path
import subprocess,json
root=Path(__file__).parent;g=json.loads((root.parent/'bulk'/'real2.grid').read_text());n=112
for b in (1,2,3):
 grid=sorted({2*v for v in g}|{sg*(448-8*k) for k in range(1,b+1) for sg in [-1,1]});print(n,b,len(grid)-1,flush=True);(root/f'grid{b}.json').write_text(json.dumps(grid));
 if len(grid)>64:continue
 subprocess.run([str(root/'enum'),str(n),str(b),str(root/f'raw{b}.bin'),*map(str,grid)],check=True)
