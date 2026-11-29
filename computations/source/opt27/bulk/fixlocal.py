from pathlib import Path
import numpy as np,json
from selective_verify import mappings
q0=np.load('local0.npz');q={k:q0[k] for k in q0.files};r=np.load('real0.npz');g=q['grid'].tolist();cg=r['grid'].tolist();ms,cs,G=mappings(14,g,cg,2);grp=np.array(ms);ps=np.array(cs);assert np.all(np.array(ms)==q['ids']);reps=np.zeros(len(G),dtype=np.uint16);reps[grp]=np.arange(len(grp),dtype=np.uint16);lab=np.fromfile('real0.bin','u1').reshape(-1,14);keep=r['grid'][lab[:,0]]>=-40;ro=r['rr'][keep];assert ps[ro].min()>=0;cut=Path('localized2.bin').stat().st_size//14;assert len(q['rr'])==cut+len(ro);q['rr'][cut:]=reps[ps[ro]];np.savez('local0.npz',**q)
