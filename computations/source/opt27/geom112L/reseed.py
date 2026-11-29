from pathlib import Path
import json,sys,numpy as np
wd=Path(__file__).resolve().parent;r=wd.parent/'geom112J';path=Path(sys.argv[1]).resolve();p=json.loads(path.read_text());old=json.loads(Path((r/'parent-path.txt').read_text()).read_text());assert p['grid']==old['grid'] and p['n']==old['n']==56
ids=np.load(r/'inherit-112.npy');v=np.r_[np.array(p['p'])/(2*p['T']),0][ids];np.savez(wd/'prepared112-1.npz',p=v);(wd/'parent-path.txt').write_text(str(path));print('prepared',p['rho'],flush=True)
