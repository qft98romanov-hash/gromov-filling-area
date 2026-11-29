from pathlib import Path
import json,numpy as np,subprocess,sys
here=Path(__file__).resolve().parent;root=here.parents[1]/'opt26';seed=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();subprocess.run([sys.executable,str(root/'fuse'/'export_primal.py'),str(seed),str(out)],check=True)
sys.path.insert(0,str(root/'cap'/'caps'));from verify_cap import check
q=10**12;s=np.load(seed);vec=s['x'];assert len(vec)==368
c=np.rint(-vec[312:]*(1-2e-7)*q).astype(np.int64);d=np.floor(s['d3'][0]*q).astype(np.int64)
file=out/'cap.json';file.write_text(json.dumps({'c':c.tolist(),'d':d.tolist(),'lambda':q},separators=(',',':')))
t,r=check(out/'optimized-L2.json',file);print('CAP plus base',r,float(r)*np.pi**2,flush=True)
