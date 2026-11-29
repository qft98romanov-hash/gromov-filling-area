"""One-sided certificate for the continuous folded-profile comass test.

Requires Python 3 and NumPy. Every bound contributing to the output is
an integer or rational comparison. Coordinates are scaled by pi/N.
"""

from fractions import Fraction
import argparse
import numpy as np


SCALE = 2**22


def machin_interval():
    def arctan_bounds(q):
        lower = sum(Fraction((-1)**j, (2*j + 1)*q**(2*j + 1)) for j in range(32))
        return lower, lower + Fraction(1, 65*q**65)
    small_low, small_high = arctan_bounds(5)
    large_low, large_high = arctan_bounds(239)
    return 16*small_low - 4*large_high, 16*small_high - 4*large_low


def sine_polynomial(t, terms):
    value = term = t
    for j in range(1, terms):
        term *= -t*t / ((2*j)*(2*j + 1))
        value += term
    return value


def sine_table(n):
    # Short decimal brackets keep the rational Taylor operations small.
    pi_low = Fraction(3141592653589793238, 10**18)
    pi_high = Fraction(3141592653589793239, 10**18)
    lo, hi = machin_interval()
    assert pi_low < lo < hi < pi_high
    assert (n-1)*pi_high < n*pi_low  # arguments below remain below pi/2
    entries = [(0, 0)]
    for k in range(1, n):
        x, y = pi_low*k/(2*n), pi_high*k/(2*n)
        lower = SCALE*sine_polynomial(x, 8)
        upper = SCALE*sine_polynomial(y, 9)
        entries.append((lower.numerator//lower.denominator,
                        -(-upper.numerator//upper.denominator)))
    entries.append((SCALE, SCALE))
    # Integer argument k denotes angle k*pi/(2n), 0 <= k <= 2n.
    return np.array(entries + entries[-2::-1], dtype=np.int64).T


def lower_product(a, b):
    return (a*b)//SCALE


def upper_product(a, b):
    return (a*b + SCALE-1)//SCALE


def verify(n):
    assert 64 <= n <= 32768 and n % 64 == 0
    lower, upper = sine_table(n)

    def sine_min(left, right):
        assert np.all((0 <= left) & (left <= right) & (right <= 2*n))
        return np.minimum(lower[left], lower[right])

    def sine_max(left, right):
        assert np.all((0 <= left) & (left <= right) & (right <= 2*n))
        return np.where((left <= n) & (n <= right), SCALE,
                        np.maximum(upper[left], upper[right]))

    caps = n//32
    fold = n//64
    peak = n//2 - 2*fold - caps
    index = np.arange(n+1, dtype=np.int64)

    def positive(x):
        return np.maximum(x, 0)

    values = (peak - positive(index-caps) + 2*positive(index-(n//2-fold))
              - 2*positive(index-(n//2+fold)) + positive(index-(n-caps)))
    assert values[0] == -values[-1]
    assert np.max(abs(values[1:]-values[:-1])) <= 1
    assert np.max(abs(values)) == peak
    plus, minus = index + values, index - values
    # On every cell F is affine. Bounds for cos(F) follow from the endpoint range.
    lo = 2*np.minimum(values[:-1], values[1:])
    hi = 2*np.maximum(values[:-1], values[1:])
    cos_upper = sine_max(n+lo, n+hi)
    cos_sq = upper_product(cos_upper, cos_upper)
    total = 0
    zust_total = 0
    hilbert_total = 0
    phases_first = [3,12] + [19]*29 + [32]
    phases_all = phases_first + [64-i for i in phases_first[::-1]]
    phase = np.repeat(phases_all, n//64)
    for i in range(n):
        right = np.flatnonzero(phase > phase[i])
        if len(right) == 0:
            continue
        cross = lower[(phase[right]-phase[i])*(n//32)]
        # The four factors are in [0,1], and alpha+/-F(alpha) is nondecreasing.
        s1 = sine_min(minus[right]-minus[i+1], minus[right+1]-minus[i])
        s2 = sine_min(plus[right]-plus[i+1], plus[right+1]-plus[i])
        c1 = sine_min(n+plus[right]-minus[i+1], n+plus[right+1]-minus[i])
        c2 = sine_min(n+minus[right]-plus[i+1], n+minus[right+1]-plus[i])
        gram = 4*lower_product(lower_product(lower_product(s1, s2), c1), c2)

        low_angle, high_angle = 2*(right-i-1), 2*(right-i+1)
        sin_lower = sine_min(low_angle, high_angle)
        sin_upper = sine_max(low_angle, high_angle)
        denominator = upper_product(upper_product(upper_product(sin_upper, sin_upper),
                                                cos_sq[i]), cos_sq[right])
        assert np.all(denominator > 0)
        p_lower = (gram*SCALE)//denominator
        assert np.all((0 <= p_lower) & (p_lower < 800*SCALE))
        # Only the proposed square roots are floating point. Exact integer inequalities
        # certify the corrected values before any of them enter the Riemann sum.
        zust_total += int(lower_product(p_lower, cross).sum())
        radicand = p_lower*SCALE
        roots = np.sqrt(radicand).astype(np.int64)
        roots -= roots*roots > radicand
        assert np.all(roots*roots <= radicand)
        assert np.all((roots+1)*(roots+1) > radicand)
        # Largest element product <800*29*SCALE² <2⁶³. Each positive row sum
        # before accumulating into a Python integer is <32768*800*29*SCALE <2⁶³.
        cell_values = lower_product(lower_product(lower_product(p_lower, roots), sin_lower), cross)
        hilbert_values = lower_product((roots*SCALE)//sin_upper, cross)
        hilbert_total += int(hilbert_values.sum())
        total += int(cell_values.sum())
    # Each cell has area (pi/n)^2. The coefficient 4/pi² cancels pi² exactly.
    return (Fraction(4*total, n*n*SCALE),
            Fraction(zust_total, n*n*SCALE) * Fraction(3141592653589793238,10**18),
            Fraction(2*hilbert_total, n*n*SCALE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=int, default=4096)
    n = parser.parse_args().grid
    lower,zust_lower,hilbert = verify(n)
    if n == 4096:
        assert min(lower,zust_lower,hilbert) > Fraction(104,100)
    print(f"Grid {n}: integral >= {lower}")
    print(f"Decimal display: {float(lower):.12f}")
    print(f"Hilbert action >= {hilbert} = {float(hilbert):.12f}...")
    print(f"Züst action >= {zust_lower} = {float(zust_lower):.12f}...")


if __name__ == '__main__':
    main()
