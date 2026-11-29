"""Check the geometric, primal and dual certificates with exact arithmetic."""
import json
import sys
from fractions import Fraction
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'oriented'))
from verify import verify as verify_base
from verify_branch import verify as verify_sectors
from check_full import check as verify_dual

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled.')
    spec = json.loads((ROOT / 'results.json').read_text())
    base = ROOT / 'bulk-L2.json'
    assert verify_base(base) == Fraction(spec['base'])
    sectors, _, rho = verify_sectors(base, ROOT / 'boundary.json')
    assert sectors == spec['sectors'] and rho == Fraction(spec['lower'])
    tang = Fraction(spec['tang_theorem_1_1'])
    assert rho > tang
    for goal in spec['strict_lower_targets']:
        assert Fraction(3141592653589793, 10**15)**2 * rho > Fraction(goal)
    if 'upper684' in spec:
        upper = verify_dual(ROOT / 'upper684.json', ROOT / 'oriented')
        assert upper == Fraction(spec['upper684']) and upper * Fraction(355, 113)**2 < Fraction(62, 10)
    upper740 = verify_dual(ROOT/'upper740.json', ROOT/'oriented')
    assert upper740 == Fraction(spec['upper740']) and upper740 * Fraction(355,113)**2 < Fraction(62,10)
    print('Verified lower coefficient of pi^2:', rho, 'with', sectors, 'boundary sector certificates.')
