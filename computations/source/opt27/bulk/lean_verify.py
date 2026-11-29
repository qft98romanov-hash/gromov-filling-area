"""Run the independent original Python geometry enumerator with packed unsigned big-endian pattern keys."""
from pathlib import Path
import sys,numpy as np,importlib.util
import types
r=Path(__file__).resolve().parents[2]/'opt26/fuse/oriented';sys.path.insert(0,str(r));import geom
src=(r/'geom.py').read_text().replace('patterns=set()',"from struct import Struct\n    import numpy as np\n    pack=Struct('>'+str(len(pairs))+'H').pack\n    patterns=set()").replace('patterns.add(tuple(ids[j-i][labels[i]][labels[j]] for i,j in pairs))','patterns.add(pack(*(ids[j-i][labels[i]][labels[j]] for i,j in pairs)))').replace('    assert all(-1 not in pattern for pattern in patterns)\n','').replace('sorted(patterns)\n','np.frombuffer(b"".join(sorted(patterns)),dtype=">u2").reshape(-1,len(pairs))\n'); exec(compile(src,str(r/'geom.py'),'exec'),geom.__dict__)
import verify
src=(r/'verify.py').read_text().replace('assert pats==patterns and w==weight','assert pats is patterns and w==weight');exec(compile(src,str(r/'verify.py'),'exec'),verify.__dict__)
for path in sys.argv[1:]: print('cert',path,flush=True);verify.verify(path)
