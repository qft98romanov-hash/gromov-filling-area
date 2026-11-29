"""Run alongside oriented/ from Gromov_Filling_Certificates.zip.
python check_dual.py dual2_bound.json
Pure Python verification of an upper bound on the signed 14/28/56 grid calibration ansatz.
The three levels, all listed disks and exact 1/2 inheritance are part of the ansatz.
The result concerns calibrated bounds expressible by this hierarchy, not the geometric filling infimum.
"""
import json
import sys
from fractions import Fraction
from itertools import combinations
from bisect import bisect_right
from pathlib import Path

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder / 'oriented'))
from geom import levels, profiles
from weights import key, geometric_weights

def check(path):
    certificate = json.loads(path.read_text())
    all_levels = []
    variables, bounded = 0, set()
    parent = None
    for level in range(3):
        spec = json.loads((folder/'oriented'/f'joint_fixed-L{level}.json').read_text())
        n, grid = spec['n'], spec['grid']
        if parent is None:
            keys, weights, patterns = profiles(n, grid)
            inherited, new = [], list(range(len(keys)))
        else:
            weights, patterns, inherited, new = levels(parent, n, grid, spec['band'])
        mapping = [None] * len(weights)
        for i in new:
            mapping[i] = variables, 1
            variables += 1
        for i, j in inherited:
            if j is not None and parent_map[j] is not None:
                variable, denominator = parent_map[j]
                mapping[i] = variable, denominator * 2
        available = {k for row in patterns for k in row}
        bounded.update(mapping[k][0] for k in available if mapping[k] and mapping[k][1] == 1)
        all_levels.append((n, patterns, mapping))
        parent_map, parent = mapping, spec
    # In a row containing a coefficient at birth, choose units at its two
    # endpoints, orthogonal to one another, and zero vectors elsewhere.
    assert bounded == set(range(variables))
    objective = [Fraction(0)] * variables
    for w, entry in zip(weights, mapping, strict=True):
        if entry:
            j, denominator = entry
            objective[j] += Fraction(w, (128*n*n) * denominator)

    # Add all 56 unrestricted signed coefficients W[i,*] in the endpoint cell.
    # The convention for the cap column is W[i,*]=-c_i.
    grid = parent['grid']
    key_ids = {k: j for j,k in enumerate(sorted(geometric_weights(n,grid)[0]))}
    label = [bisect_right(grid,4*n-abs(8*i-4))-1 for i in range(n)]
    row = []
    for i,j in combinations(range(n+1),2):
        if j == n:
            row.append(len(mapping)+i)
        else:
            row.append(key_ids[key(n,j-i,label[i],label[j],len(grid)-1)])
    extension = [(variables+i,1) for i in range(n)]
    all_levels.append((n+1, [row], mapping+extension))
    objective += [Fraction(1 if i==0 else -1,2*n) for i in range(n)]
    variables += n
    # Unit-phase samples generate necessary inequalities for feasibility.
    # The integer scale for their determinants is 10^10. Dual multipliers
    # have denominator 10^11, and all three inheritance factors divide 4.
    S, Q = 10**10, 10**11
    residual = [0] * variables
    dual_sum = 0
    for lvl, index, vectors, numerator in certificate['rows']:
        n, patterns, mapping = all_levels[lvl]
        assert type(numerator) is int and numerator >= 0
        assert len(vectors) == n and 0 <= index < len(patterns)
        assert all(type(x) is int and type(y) is int and x*x + y*y <= S for x,y in vectors)
        dual_sum += numerator
        for ((a,b),(c,d)), k in zip(combinations(vectors,2), patterns[index], strict=True):
            if mapping[k] is not None:
                j, denominator = mapping[k]
                residual[j] += numerator*(a*d-b*c)*(4//denominator)
    result = Fraction(dual_sum, Q) + sum(abs(c - Fraction(v, 4*S*Q)) for c,v in zip(objective,residual,strict=True))
    assert result == Fraction(certificate['exact'])
    print(f'{variables} free coefficients, {len(certificate["rows"])} rational inequalities')
    print(f'certified upper bound divided by pi^2 = {result}')
    print(f'upper bound using pi < 355/113: {float(result * Fraction(355,113)**2):.9f}')
    return result

if __name__ == '__main__':
    check(Path(sys.argv[1]))
