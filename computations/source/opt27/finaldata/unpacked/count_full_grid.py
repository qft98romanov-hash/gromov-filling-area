"""Orbit counts for the integer-grid Gromov boundary profile with even n."""
import argparse
from math import gcd


def phi(m):
    return sum(gcd(m, i) == 1 for i in range(1, m + 1))


def all_orbits(n, h):
    if n < 2 or n % 2 or h < 1 or h % 2 != 1:
        raise ValueError("n must be even and h must be positive and odd")
    size = h + 1
    powers = {n // m: phi(m) for m in range(1, n + 1, 2) if n % m == 0}
    total = 0
    for start in range(size):
        # Mirror-preimage endpoint of each rotation term.
        row = [0] * size
        row[start] = 1
        for degree in range(n + 1):
            if degree in powers:
                total += powers[degree] * row[h - start]
            if degree == n // 2 - 1:
                total += n * (row[h // 2] + row[h // 2 + 1])
            if degree < n:
                row = [a+b+c for a,b,c in zip([0]+row, row, row[1:]+[0])]
    quotient, remainder = divmod(total, 4 * n)
    assert remainder == 0
    return quotient


def counts(n, widths):
    if any(not 0 < b < n // 2 for b in widths):
        raise ValueError("require 0 < b < n/2")
    total = all_orbits(n, n - 1)
    return [total - all_orbits(n, n - 1 - 2 * b) for b in widths]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('n', type=int)
    parser.add_argument('widths', nargs='+', type=int)
    args = parser.parse_args()
    print(*counts(args.n, args.widths))
