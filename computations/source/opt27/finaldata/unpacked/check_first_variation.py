"""Exact first variation test for the boundary loop of the base calibration."""
from pathlib import Path
from itertools import combinations
from fractions import Fraction
import sys
from verify_branch import get_boundary

def check(basefile):
    spec, edges = get_boundary(basefile)
    n = spec['n']
    signs = [-1] + [1] * (n - 1)
    g = [0] * n
    for (i,j), w in zip(combinations(range(n), 2), edges, strict=True):
        g[i] += w * signs[j]
        g[j] -= w * signs[i]
    a = [g[0]] + [0] * (n - 1)
    for i in range(1,n):
        a[i-1] += g[i]
    current = 0
    cumulative = []
    for j in range(n//2):
        current += a[j] - a[n-1-j]
        cumulative.append(current)
    assert min(cumulative) > 0
    print('All', n//2, 'cumulative sums positive. Smallest:', Fraction(min(cumulative),spec['T']))
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Verification uses assertions.')
    check(Path(sys.argv[1]))
