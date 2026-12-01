"""Exact boundary-flux check, including every midpoint break.

The old table is constant on each original bin. A midpoint tent introduces
an additional break at the middle of that bin: checking only the endpoints
misses the entire correction, which vanishes at both endpoints.
"""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def verify(certificate):
    doc = json.loads(Path(certificate).read_text())
    w = np.load(ROOT / "elliott/weights96.npy")
    n = 96
    den = 80331904
    assert doc["n"] == n and doc["norm_denominator"] == den
    q = doc["Q"]
    c = doc["c"]
    assert q > 0 and len(c) == n
    # Signed cyclic transfer of each cap column to the row with old anchor 0.
    cc = [c[0]] + [-c[96-k] for k in range(1, 96)]
    blo = 2*np.arange(n)
    bhi = blo+2
    values = []
    for a in range(n):
        row = []
        for x2 in [2*a, 2*a+1, 2*a+2]:
            old2 = 0
            for d in range(1, n):
                lo2 = abs(x2-2*d)
                hi2 = 2*n-abs(2*n-x2-2*d)
                lengths = np.maximum(0, np.minimum(hi2, bhi)-np.maximum(lo2, blo))
                # Each length is 0,1,2; this sum is far below int64 overflow.
                assert int(np.max(abs(w[d, a]))) * 2*n < 2**63
                old2 += int(w[d, a] @ lengths)
            correction2 = 0
            for k in range(n):
                d2 = 2*k+1
                lo2 = abs(x2-d2)
                hi2 = 2*n-abs(2*n-x2-d2)
                length2 = (max(0, min(hi2, 1)-max(lo2, 0))
                           + max(0, min(hi2, 2*n)-max(lo2, 2*n-1)))
                correction2 -= den*cc[k]*length2
            row.append(q*old2+correction2)
        values.append(row)
    assert sum(c)-2*c[0] >= 0
    negative = [(a, row) for a, row in enumerate(values) if min(row) < 0]
    assert not negative, negative
    return {
        "passed": True,
        "points_per_original_bin": ["left", "midpoint", "right"],
        "minimum_numerator": min(map(min, values)),
        "minimum_midpoint_numerator": min(row[1] for row in values),
        "row_flux_denominator": 2*q*den,
        "new_row_nonnegative": True,
        "rows": values,
        "conclusion": "All boundary row fluxes are nonnegative; B_abs equals B_lin."
    }


if __name__ == "__main__":
    path = (Path(sys.argv[1]) if len(sys.argv) > 1 else
            ROOT / "enhancement/refined_certificate.json")
    out = verify(path)
    target = ROOT / "audit/refined_flux_halfgrid_checked.json"
    target.write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
