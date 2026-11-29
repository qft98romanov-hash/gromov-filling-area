from pathlib import Path
from zipfile import is_zipfile
import time,shutil
p=Path('dual-trial.npz');d=Path('samples');last=0
for i in range(600):
 if p.stat().st_mtime_ns!=last and is_zipfile(p):
  t=p.stat().st_mtime_ns; l=Path('dual.log').read_text().strip().splitlines()[-1].split();j=int(l[0]);a=d/f'iter{j+1}.npz';shutil.copyfile(p,a)
  if p.stat().st_mtime_ns==t and is_zipfile(a):last=t;print(j+1,flush=True)
  else:a.unlink(missing_ok=True)
 time.sleep(1)
