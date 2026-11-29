"""Check the definite matrices of each base level with exact integer Gram residuals."""
from check_gram_phase import certify
from pathlib import Path
import sys,json
from itertools import combinations
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'oriented'))
from geom import profiles
def check(path):
    z=json.loads(path.read_text())
    if 'parent' in z: check(path.parent/z['parent'])
    n=z['n'];pat=profiles(n,z['grid'],z.get('band'))[2];p=z['p']
    i,j=np.triu_indices(n,1)
    for c,d in zip(pat,z['d'],strict=True):
        h=np.diag(np.array([2*x for x in d],object));k=h*0
        k[i,j]=[p[v] for v in c];k[j,i]=-k[i,j]
        certify(h,k)
    print(n,len(pat),'exact Gram-residual checks.',flush=True)
if __name__=='__main__':check(Path(sys.argv[1]))
