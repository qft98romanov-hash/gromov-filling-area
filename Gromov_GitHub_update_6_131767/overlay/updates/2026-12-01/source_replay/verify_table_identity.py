"""Connect the full norm replay's reconstructed table to the archived data96 table."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
REPO=ROOT/'gromov-filling-area-lean-7125c395d135aa86b8dd447774d25e5e0c7c681e'
D=REPO/'overnight/2026-11-30-six-hours'
sys.path.insert(0,str(D))
from dualdepth96 import Model
from replay96 import reconstruct
m=Model(SimpleNamespace(output='dualdepth96'))
doc=json.loads((D/'dualdepth96/frontload/proof-scan-00128.json').read_text())
big,half,kernel=reconstruct(m,doc)
archived=np.loadtxt(REPO/'data96/weights.txt',dtype=np.int64).reshape(96,96,96)
archived_half=np.loadtxt(REPO/'data96/parity-weights.txt',dtype=np.int64).reshape(48,48,48)
archived_kernel=np.loadtxt(REPO/'data96/mode-allowance.txt',dtype=np.int64).reshape(48,3,3)
assert np.array_equal(big,archived), 'Archived 96-pair table does not match reconstruction'
assert np.array_equal(big,np.load(ROOT.parent/'elliott/weights96.npy')), 'Our working table differs'
assert np.array_equal(half,archived_half), 'Archived 48-pair parity table does not match'
assert np.array_equal(kernel[:,:3,:3],archived_kernel), 'Archived rounded allowance differs'
report={'status':'passed','scope':'Every entry of the archived full table, our working table, parity table and rounded allowance matches the table reconstructed from pinned coefficient JSON files.',
 'shape':[96,96,96], 'full_table_entries':int(big.size),
 'canonical_little_endian_int64_data_sha256':hashlib.sha256(big.astype('<i8').tobytes()).hexdigest(),
 'coefficient_json_sha256':hashlib.sha256((D/'dualdepth96/frontload/proof-scan-00128.json').read_bytes()).hexdigest()}
(ROOT/'table_identity.json').write_text(json.dumps(report,indent=2)+'\n')
print('FULL TABLE IDENTITY PASSED',json.dumps(report),flush=True)
