"""Independent optional check: all coefficients of det(tI+H_real) strictly positive."""
import sys,json
from pathlib import Path
from itertools import combinations
from geom import profiles
try: from flint import fmpz_mat
except ImportError:
    sys.path.insert(0,str(Path(__file__).parent/'deps'))
    from flint import fmpz_mat

def check(path):
    p=Path(path);s=json.loads(p.read_text());n=s['n']
    if 'parent' in s:check(p.parent/s['parent'])
    pats=profiles(n,s['grid'],s.get('band'))[2]
    for seq,d in zip(pats,s['d']):
        m=fmpz_mat(2*n,2*n)
        for i,x in enumerate(d):
            m[i,i]=m[i+n,i+n]=-2*x
        for idx,(i,j) in zip(seq,combinations(range(n),2)):
            val=s['p'][idx];m[i,j+n]=m[j+n,i]=val;m[j,i+n]=m[i+n,j]=-val
        assert all(z>0 for z in m.charpoly())
    print('exact characteristic polynomials',n,len(pats),flush=True)
if __name__=='__main__':check(sys.argv[1])
