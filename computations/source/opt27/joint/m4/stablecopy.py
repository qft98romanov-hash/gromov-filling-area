from pathlib import Path
import io,sys,shutil,time,numpy as np
fr,to=map(Path,sys.argv[1:3]);
for k in range(45):
 try:
  raw=fr.read_bytes();f=np.load(io.BytesIO(raw));fields={n:f[n] for n in f.files};to.write_bytes(raw);break
 except (OSError,ValueError,EOFError,Exception):time.sleep(.3)
else:raise IOError('No consistent trial checkpoint')
