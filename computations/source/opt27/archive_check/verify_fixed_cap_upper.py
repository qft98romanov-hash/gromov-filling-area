"""Exact ceiling for a fixed bulk ray and one constant boundary-cap column."""
import sys
import json
from bisect import bisect_right
from fractions import Fraction
from itertools import combinations
from math import isqrt
from pathlib import Path

try:
    from verify_branch import get_boundary, geometric_weights, key
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "opt26" / "cap"))
    from verify_branch import get_boundary, geometric_weights, key

def verify(basefile, capfile, interiorfile):
    base, edges = get_boundary(basefile)
    z = json.loads(Path(capfile).read_text())
    n, T, grid = base['n'], base['T'], base['grid']
    Q, unit = z['weightscale'], z['scale']
    assert isinstance(Q, int) and isinstance(unit, int) and min(Q, unit) > 0
    total_weight = 0
    action_num = 0
    first_moment = [0] * n
    pairs = list(combinations(range(n), 2))
    for w, x in z['tests']:
        assert len(x) == n and type(w) == int and w > 0
        assert all(type(a) == int and abs(a) <= unit for a in x)
        row = [0] * n
        for (i, j), a in zip(pairs, edges, strict=True):
            row[i] -= a * x[j]
            row[j] += a * x[i]
        action_num += w * sum(abs(a) * isqrt(unit**2-b*b) for a, b in zip(row, x))
        total_weight += w
        for i in range(n):
            first_moment[i] += w*x[i]
    A = Fraction(action_num, Q*T*unit**2)
    sigma = [-1] + [1]*(n-1)
    residual = sum(abs(s-a) for s, a in zip(sigma, (Fraction(b, Q*unit) for b in first_moment)))
    C = Fraction(total_weight, Q) + residual
    B = Fraction(base['rho'])
    slope = B - A / (2*n)
    assert slope >= 0
    small = slope + C / (2*n)
    q = json.loads(Path(interiorfile).read_text())
    x, U, a, b, D = q['profile_num'], q['profile_den'], q['xs'], q['ys'], q['unit']
    assert all(type(j) == int for j in [U, D, *x, *a, *b]) and U > 0 and D > 0
    assert all(len(h) == n for h in (x, a, b))
    assert all(abs(v) < (4*n-8)*U for v in x)
    assert all(abs(i-j) < 8*U for i, j in zip(x, x[1:]+[-x[0]]))
    scaled_grid = [k*U for k in grid]
    assert not (set(x) & set(scaled_grid))
    labels = [bisect_right(scaled_grid, v)-1 for v in x]
    assert all(i*i + j*j <= D*D for i, j in zip(a, b))
    ids = {k: j for j, k in enumerate(sorted(geometric_weights(n, grid)[0]))}
    total = 0
    for i, j in pairs:
        edge = key(n, j-i, labels[i], labels[j], len(grid)-1)
        total += base['p'][ids[edge]] * (a[i]*b[j] - a[j]*b[i])
    L = Fraction(abs(total), T*D**2)
    assert L == Fraction(q['action']) and L > 0
    return small, slope/L + C/(2*n), L

if __name__ == '__main__':
    from math import pi
    bound, ray_bound, local = verify(*sys.argv[1:])
    print('interior lower norm', local)
    print('ceiling fixed normalization', bound, float(bound)*pi**2)
    print('ceiling arbitrary nonnegative normalization', ray_bound, float(ray_bound)*pi**2)
