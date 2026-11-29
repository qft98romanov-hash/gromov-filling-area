"""Check the first variation of a signed certificate on every equivariant trace.

From the archive root run
    python traces/check_trace_stationarity.py traces/med56C.json

The only import outside the Python standard library is the copy of weights.py
in the archive's oriented directory. All coefficients and all integrals here
are exact; the output gives the extrema of G divided by pi**2.
"""
import bisect
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oriented"))
from weights import geometric_weights, key

MED56C = "41336e2b60b586691cb4e8f10fecea1f1671f4ebdc34eb627ab0d3f3eacbe06e"


def variation(path):
    cert = json.loads(path.read_text())
    n, grid = cert["n"], cert["grid"]
    coefficients = dict(zip(sorted(geometric_weights(n, grid)[0]), cert["p"], strict=True))
    steps = 8 * n
    # Interval j has midpoint (2j+1)/16. Hence the triangular coordinate
    # at every sampled phase is an odd integer after multiplication by 16.
    thresholds = [2 * point for point in grid]
    n_intervals = len(grid) - 1

    def data(j):
        phase = j % (2 * steps)
        sign = 1 if phase < steps else -1
        u = phase % steps
        coordinate_times_16 = sign * (8 * n - 2 * u - 1)
        cell = bisect.bisect_right(thresholds, coordinate_times_16) - 1
        assert 0 <= cell < n_intervals
        return u, sign, cell

    # As tau moves past u, -1_{u>tau} changes by +1. The term
    # +1_{v>tau} changes by -1 as it moves past v. The integral over t
    # contributes 1/8 for each midpoint, already included in the denominator.
    changes = [0] * steps
    for k in range(1, n):
        for j in range(2 * steps):
            u, sign_i, cell_i = data(j)
            v, sign_j, cell_j = data(j - 8 * k)
            coeff = coefficients[key(n, k, cell_i, cell_j, n_intervals)]
            term = (n - k) * coeff * sign_i * sign_j
            changes[u] += term
            changes[v] -= term
    values = [0]
    for change in changes:
        values.append(values[-1] + change)
    assert values[-1] == 0
    scale = 8 * n**2 * cert["T"]
    return (Fraction(min(values), scale), Fraction(max(values), scale),
            [j for j, value in enumerate(values) if value == 0], steps)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for argument in sys.argv[1:]:
        path = Path(argument)
        lo, hi, zeros, steps = variation(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() == MED56C:
            assert lo == Fraction(-108988004856384308176303, 3500182002501997005257064)
            assert hi == 0 and zeros == [0, steps]
        print(f"{path.name}: min(G/pi²) = {lo}, max(G/pi²) = {hi}")
        print("Zeros at tau =", ", ".join(str(Fraction(j, 8)) for j in zeros))
