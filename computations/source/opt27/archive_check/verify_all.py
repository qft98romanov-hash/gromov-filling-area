"""Check the geometric, primal and dual certificates with exact arithmetic."""
import json
import sys
from fractions import Fraction
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'oriented'))
from verify import verify as verify_base
from verify_branch import verify as verify_sectors
from verify_fixed_cap_upper import verify as ray_ceiling
from verify_two_atoms import check as fixed_ceiling
from check_integral import boundary_action
from check_first_variation import check as first_variation
from check_full import check as verify_dual

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled.')
    spec = json.loads((ROOT / 'results.json').read_text())
    base = ROOT / 'bulk-L2.json'
    for level in range(3):
        boundary_action(ROOT / f'bulk-L{level}.json')
    assert verify_base(base) == Fraction(spec['base'])
    from geom import _profiles
    _profiles.cache_clear()
    sectors, _, rho = verify_sectors(base, ROOT / 'boundary.json')
    assert sectors == spec['sectors'] and rho == Fraction(spec['lower'])
    tang = Fraction(spec['tang_theorem_1_1'])
    assert rho > tang
    for goal in spec['strict_lower_targets']:
        assert Fraction(3141592653589793, 10**15)**2 * rho > Fraction(goal)
    for name in ('upper_base','upper_with_column'):
        upper=verify_dual(ROOT/(name+'.json'),ROOT/'oriented')
        assert upper == Fraction(spec[name])
        assert upper * Fraction(355,113)**2 < Fraction(62,10)
    _, limit = fixed_ceiling(ROOT / 'fixed_M1_base.json', ROOT / 'fixed_M1_upper.json')
    assert limit * Fraction(355,113)**2 < Fraction(61,10)
    normal, any_scale, _ = ray_ceiling(ROOT/"fixed_M2_base.json", ROOT/"fixed_ray_tests.json",ROOT/"fixed_ray_interior.json")
    assert any_scale * Fraction(355,113)**2 < Fraction(61,10)
    first_variation(base)
    print('Verified lower coefficient of pi^2:', rho, 'with', sectors, 'boundary sector certificates.')
