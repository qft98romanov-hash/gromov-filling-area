"""Check an unsigned Riemannian calibration using integer arithmetic."""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import json
import sys

from geom import profiles, levels


def positive_definite(matrix):
    """Bareiss elimination on the integer symmetric matrix, with positive pivots."""
    matrix = [row.copy() for row in matrix]
    previous = 1
    for i in range(len(matrix)):
        pivot = matrix[i][i]
        if pivot <= 0:
            return False
        for j in range(i + 1, len(matrix)):
            for k in range(j, len(matrix)):
                numerator = matrix[j][k] * pivot - matrix[j][i] * matrix[i][k]
                quotient, remainder = divmod(numerator, previous)
                assert remainder == 0
                matrix[j][k] = matrix[k][j] = quotient
        previous = pivot
    return True


def check(path, repair=False):
    data = json.loads(path.read_text())
    n, grid = data['n'], data['grid']
    parent = None
    if 'parent' in data:
        parent = check(path.with_name(data['parent']))
        weights, patterns, inherited, _ = levels(parent, n, grid, data['band'])
    else:
        _, weights, patterns = profiles(n, grid)
        inherited = []
    p, witnesses = data['p'],data['d']
    local = 'local_t' in data
    if local: assert len(data['local_t'])==len(patterns)
    else:
        t,ell=data['t'],data['l']
        assert len(t)==len(ell)==len(weights)
        assert all(isinstance(q,int) and q>=0 for row in (t,ell) for q in row)
        assert all(w*w<=4*u*v for w,u,v in zip(p,t,ell))
    assert len(p)==len(weights)
    assert len(witnesses) == len(patterns)
    assert all(isinstance(q,int) and q>=0 for q in p)
    largest_budget = 0
    for position,(pattern, diagonal) in enumerate(zip(patterns, witnesses)):
        assert len(diagonal) == n and all(isinstance(v,int) for v in diagonal)
        matrix = [[0]*n for _ in range(n)]
        if local:
            local_t=data['local_t'][position]
            assert len(local_t)==len(pattern)
            assert all(isinstance(q,int) and q>0 for q in local_t)
            local_l=[(p[e]**2+4*v-1)//(4*v) for e,v in zip(pattern,local_t)]
        else:
            local_t=[t[e] for e in pattern]
            local_l=[ell[e] for e in pattern]
        for (i,j), value in zip(combinations(range(n), 2), local_t):
            matrix[i][j] = matrix[j][i] = value
        for i,value in enumerate(diagonal):
            matrix[i][i] = value
        pad = 1
        while not positive_definite(matrix):
            assert repair, "PSD witness failed"
            for i in range(n):
                diagonal[i] += pad
                matrix[i][i] += pad
            pad *= 2
        budget = sum(diagonal) + 4*sum(local_l) + 2*sum(local_t)
        largest_budget = max(largest_budget, budget)
    if repair:
        data['T'] = max(10**8 if parent else 0, (largest_budget + 3)//4)
        path.write_text(json.dumps(data, separators=(',',':')))
    denominator = data['T']
    assert isinstance(denominator,int) and denominator > 0
    assert largest_budget <= 4*denominator
    for e,old in inherited:
        assert (p[e] == 0 if old is None else
                2*parent['T']*p[e] <= denominator*parent['p'][old])
    rho = Fraction(sum(m*q for m,q in zip(weights,p)),128*n*n*denominator)
    from math import pi
    print(n, len(patterns), rho, float(rho)*pi*pi, flush=True)
    return data

if __name__ == '__main__':
    check(Path(sys.argv[1]),repair='--repair' in sys.argv)
