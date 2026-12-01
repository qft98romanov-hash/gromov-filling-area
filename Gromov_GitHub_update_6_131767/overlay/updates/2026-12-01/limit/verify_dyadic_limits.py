"""Exact arithmetic for any finite number of additive dyadic generations.

The geometric isolation and coarea arguments are in dyadic_limits_RU.txt.
This script verifies the first-column certificate, rational algebra and
decimal bounds. It does not formalize those geometric arguments.
"""
from fractions import Fraction as F
from pathlib import Path
import json
from verify_full_column_upper import verify as verify_column_upper
from verify_limit_decimals import atan_bounds, decimal_enclosure

ROOT = Path(__file__).resolve().parent

def recompute():
    U = verify_column_upper(ROOT / 'full_column_upper_refined_exact.json')
    base = F(2395288871, 3855931392)
    linear = base + (1 + U) / 192
    absolute = base + (3 + U) / 384
    tail = F(1, 192)
    assert linear - tail == base + U / 192
    assert absolute - tail == base + (1 + U) / 384
    a, b = atan_bounds(5)
    c, d = atan_bounds(239)
    pi_low, pi_high = 16*a - 4*d, 16*b - 4*c
    assert linear * pi_high**2 < F('6.184280') < F('6.2')
    assert F('6.2') < absolute * pi_low**2
    assert absolute * pi_high**2 < F('6.209024')
    assert absolute * pi_high < 2  # Therefore absolute*pi^2 < 2*pi.
    result = {
        'schema': 'fixed-base-triangular-dyadic-upper-v1',
        'initial_antipodal_pairs': 96,
        'base_coefficient_of_pi_squared': str(base),
        'first_generation_score_upper': str(U),
        'finite_generation_tail_coefficient': str(tail),
        'finite_generation_formula': 'For K>=1, upper coefficient = uniform_upper_coefficient - tail_coefficient * 2**(1-K).',
        'linear': {
            'uniform_upper_coefficient_of_pi_squared': str(linear),
            'decimal_interval': decimal_enclosure(linear*pi_low**2, linear*pi_high**2),
            'strict_display_bound': '6.184280',
            'excludes_6_2': True,
        },
        'absolute': {
            'uniform_upper_coefficient_of_pi_squared': str(absolute),
            'decimal_interval': decimal_enclosure(absolute*pi_low**2, absolute*pi_high**2),
            'strict_display_bound': '6.209024',
            'excludes_6_2': False,
            'strictly_below_two_pi': True,
        },
    }
    return result

def main():
    output = recompute()
    stored = json.loads((ROOT / 'dyadic_upper_limits.json').read_text(encoding='utf-8'))
    assert output == stored, 'Stored dyadic bounds differ from exact recomputation'
    for label in ('linear', 'absolute'):
        print(label, output[label]['decimal_interval'])
    print('Verified: all finite linear dyadic bounds < 6.184280 < 6.2.')
    print('Verified: absolute dyadic ceiling < 6.209024 < 2*pi; this ceiling does not exclude 6.2.')

if __name__ == '__main__':
    main()
