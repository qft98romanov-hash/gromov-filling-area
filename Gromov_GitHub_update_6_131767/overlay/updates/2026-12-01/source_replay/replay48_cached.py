"""Replay the published 48-pair ancestor using its shipped exact neighbor kernel.
Only Strong.verify_files is selected differently from strong_audit.main.
Every profile is still visited, at the unchanged published integer budget.
The cached kernel certifies new matrices by diagonal dominance of their exact
integer difference from an already proved reference matrix.
"""
from pathlib import Path
from types import SimpleNamespace
from fractions import Fraction
import sys,json,time,hashlib
BASE=Path(__file__).resolve().parent
D=BASE/'gromov-filling-area-lean-7125c395d135aa86b8dd447774d25e5e0c7c681e/overnight/2026-11-30-six-hours'
sys.path.insert(0,str(D))
import strong_audit as sa
m=sa.Strong(SimpleNamespace(depth=3,output='correct48d3'))
m.verify_files=('sparseneighbor48.dylib','verify48.dylib')
path=D/'dualdepth96/parent48.json'
doc=json.loads(path.read_text())
assert hashlib.sha256(path.read_bytes()).hexdigest()=='5fc1d58cbdb6740f9008ef9169b5d08f21458c7c19b27cab24580d3539ed61d3'
sa.old.verify_modes()
t0=time.time()
result=sa.audit(m,doc,0,m.folder/'exhaustive','parent48_cached',None,3,True)
assert str(result[0])==doc['ratio']
report={
 'status':'passed','scope':'Full inherited 48-pair norm certificate, all profiles, unchanged budget.',
 'ratio':str(result[0]),'internal_budget':str(result[1]),
 'outer_profiles':int(m.outer.starts[-1]),'inner_profiles':len(m.deep),
 'first_kernel':'sparseneighbor48.cpp from pinned original supplement',
 'fallback_kernel':'verify48.cpp from pinned original supplement',
 'seconds':time.time()-t0,
 'completed_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
}
(BASE/'replay48_result.json').write_text(json.dumps(report,indent=2)+'\n')
print('FRESH CACHED48 PASSED',json.dumps(report),flush=True)
