"""Verify the additional pair of quarter-point corrections after the midpoint correction."""
from pathlib import Path
from itertools import combinations
from fractions import Fraction
import hashlib
import json
from verify_branch import DIRECTIONS, get_boundary, positive

ROOT = Path(__file__).resolve().parent

def check_child():
    basepath = ROOT/'optimized-L2.json'
    parentpath = ROOT/'lower_cap.json'
    cert = json.loads((ROOT/'ancestor.json').read_text())
    assert hashlib.sha256(basepath.read_bytes()).hexdigest() == cert['base_sha256']
    assert hashlib.sha256(parentpath.read_bytes()).hexdigest() == cert['parent_sha256']
    base, edges = get_boundary(basepath)
    parent = json.loads(parentpath.read_text())
    n, T = base['n'], base['T']
    m = n+1
    Q, R = parent['Q'], cert['Q']
    scale, rest = divmod(R,Q)
    assert rest == 0 and scale > 0
    col=cert['child_column']
    assert len(col) == m and all(type(x) is int for x in col) and col[-1]>0
    split = {tuple(x['path']):x['pair'] for x in parent['splits']}
    for leaf,d_new in zip(parent['leaves'],cert['new_diagonals'],strict=True):
        real=[[0]*(m+1) for _ in range(m+1)]
        imag=[[0]*(m+1) for _ in range(m+1)]
        for i,d in enumerate(leaf['d']): real[i][i]=2*T*scale*d
        assert type(d_new) is int and d_new>=0
        real[m][m]=2*T*d_new
        for (i,j),w in zip(combinations(range(n),2),edges,strict=True): imag[i][j]=R*w
        for i,c in enumerate(parent['c']): imag[i][n]=-T*scale*c
        for i,c in enumerate(col): imag[i][m]=-T*c
        budget=1000*(sum(leaf['d'])*scale+d_new)
        path=tuple(leaf['path'])
        for depth,(angle,tau) in enumerate(zip(path,leaf['t'],strict=True)):
            i,j=split[path[:depth]]; a,b=DIRECTIONS[angle];mu=scale*tau
            real[i][j]-=mu*T*a; imag[i][j]-=mu*T*b
            budget-=mu*(1306 if a and b else 923)
        assert budget<=1000*R
        positive(real,imag)
    cap=Fraction(base['rho'])+Fraction(sum(parent['c'])-2*parent['c'][0],2*n*Q)
    gain=Fraction(col[-1],4*n*R)
    assert gain==Fraction(cert['gain']) and cap==Fraction(cert['old_rho'])
    assert cap+gain==Fraction(cert['rho'])
    return cap+gain

if __name__=='__main__': print('Quarter-point correction certified; area/pi^2 =',check_child())
