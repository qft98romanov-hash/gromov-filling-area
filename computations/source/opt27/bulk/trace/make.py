import sys,json,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[3]/'opt26'/'fuse'/'oriented';sys.path.insert(0,str(root))
from weights import key,geometric_weights
arg=sys.argv[1] if len(sys.argv)>1 else root/'joint_fixed-L2.json'
z=json.loads(Path(arg).read_text());n=z['n'];g=z['grid']; m=len(g)-1;codes=dict(zip(sorted(geometric_weights(n,g)[0]),z['p']));w=np.array([[[codes.get(key(n,k,i,j,m),0) for j in range(m)] for i in range(m)] for k in range(n)],np.int64)
with open(Path(__file__).with_name('tab.dat'),'w') as f:
 print(n,m,z['T'],file=f);print(*g,file=f);np.savetxt(f,w.reshape(-1,m),fmt='%d')
