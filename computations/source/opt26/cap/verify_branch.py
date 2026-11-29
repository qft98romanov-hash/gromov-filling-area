"""Check every conditional positivity certificate with integer arithmetic."""
import json
from bisect import bisect_right
import sys
from itertools import combinations
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'oriented'))
from weights import geometric_weights, key

def get_boundary(path):
    base = json.loads(Path(path).read_text())
    n = base['n']
    grid = base['grid']
    assert n % 2 == 0 and all(u % 8 == 0 for u in grid)
    keys = {k: pos for pos, k in enumerate(sorted(geometric_weights(n, grid)[0]))}
    labels = [bisect_right(grid, 4*n - abs(8*i - 4)) - 1 for i in range(n)]
    edges = [base['p'][keys[key(n, j-i, labels[i], labels[j], len(grid)-1)]]
             for i, j in combinations(range(n), 2)]
    return base, edges
DIRECTIONS=((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))

def positive(real,imag):
    """Round each Schur complement down in Hermitian Loewner order."""
    n=len(real)
    for i in range(n):
        pivot=real[i][i]
        assert pivot>0
        for j in range(i+1,n):
            a,b=real[i][j],imag[i][j]
            if a or b:
                for k in range(j,n):
                    c,d=real[i][k],imag[i][k]
                    real[j][k]-=(a*c+b*d)//pivot
                    imag[j][k]-=(a*d-b*c)//pivot
            real[j][j]-=2*n

def verify(basefile,filename):
    data=json.loads(Path(filename).read_text());base,weights=get_boundary(basefile)
    n=base['n'];T=base['T'];Q=data['Q'];col=data['c'];m=n+1
    assert type(Q)==int and Q>0 and len(col)==n and all(type(x)==int for x in col)
    splits={tuple(s['path']):s['pair'] for s in data['splits']}
    leaves={tuple(c['path']):c for c in data['leaves']}
    assert len(splits)==len(data['splits']) and len(leaves)==len(data['leaves'])
    seen=set()
    def visit(path,cs):
        assert path not in seen
        seen.add(path)
        if path in splits:
            assert path not in leaves
            pair=splits[path]
            assert len(pair)==2 and all(type(t)==int for t in pair) and 0<=pair[0]<pair[1]<m
            for j in range(8):visit(path+(j,),cs+[(pair[0],pair[1],j)])
            return
        leaf=leaves[path];d=leaf['d'];tau=leaf['t']
        assert len(d)==m and len(tau)==len(cs)
        assert all(type(z)==int and z>=0 for z in d+tau)
        budget=1000*sum(d);re=[[0]*m for _ in range(m)];im=[[0]*m for _ in range(m)]
        for i in range(m):re[i][i]=2*T*d[i]
        for w,(i,j) in zip(weights,combinations(range(n),2),strict=True):
            im[i][j]=Q*w
        for i,c in enumerate(col):im[i][n]=-T*c
        for (i,j,ang),u in zip(cs,tau,strict=True):
            a,b=DIRECTIONS[ang]
            re[i][j]-=u*T*a;im[i][j]-=u*T*b
            budget-=u*(1306 if a and b else 923)
        assert budget<=1000*Q
        positive(re,im)
    visit((),[])
    assert seen==set(splits)|set(leaves) and len(leaves)==1+7*len(splits)
    # Each angular sector has half-width pi/8. For axes cos(pi/8)>923/1000,
    # and for diagonals sqrt(2)*cos(pi/8)>1306/1000. These follow from
    # cos(pi/8)^2=(2+sqrt(2))/4 and 1414/1000<sqrt(2).
    assert 1414**2<2*1000**2 and 4*923**2 < 3414*1000 and 2*1306**2 < 3414*1000
    extra=Fraction(sum(col)-2*col[0],Q)
    return len(leaves),extra,Fraction(base['rho'])+extra/(2*n)
if __name__=='__main__':
    print(*verify(*sys.argv[1:]),sep='\n')
