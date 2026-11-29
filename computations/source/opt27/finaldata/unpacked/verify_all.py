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
from check_block import check as dyadic_multiplier
from pi_bounds import pi_bounds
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
    count_197, _, weaker = verify_sectors(base, ROOT/'boundary197.json')
    assert count_197 == spec['sectors_197'] and weaker == Fraction(spec['lower_197']) and weaker < rho
    tang = Fraction(spec['tang_theorem_1_1'])
    assert rho > tang
    pi_lo,pi_hi=pi_bounds()
    for goal in spec['strict_lower_targets']:
        assert pi_lo**2 * rho > Fraction(goal)
    for name in ('upper_base','upper_with_column'):
        upper=verify_dual(ROOT/(name+'.json'),ROOT/'oriented')
        assert upper == Fraction(spec[name])
        assert upper * pi_hi**2 < Fraction(62,10)
    from check_mix import check_reservation
    ud=verify_dual(ROOT/'upper_dyadic.json',ROOT/'oriented')
    assert ud == Fraction(spec['upper_dyadic'])
    reserved=check_reservation(ROOT/'upper_dyadic.json')
    assert ud * pi_hi**2 < Fraction(616943,100000)
    print('Dyadic upper coefficient and reserved phase masses:',ud,reserved,flush=True)
    tail = dyadic_multiplier(ROOT/'dyadic_block8.json')
    print('Upper after extra dyadic levels, rational upper approximation:', pi_hi**2 * (Fraction(spec['upper_with_column']) + tail/224))
    _, limit = fixed_ceiling(ROOT / 'fixed_M1_base.json', ROOT / 'fixed_M1_upper.json')
    assert limit * pi_hi**2 < Fraction(61,10)
    normal, any_scale, _ = ray_ceiling(ROOT/"fixed_M2_base.json", ROOT/"fixed_ray_tests.json",ROOT/"fixed_ray_interior.json")
    assert any_scale * pi_hi**2 < Fraction(61,10)
    first_variation(base)
    print('Verified lower coefficient of pi^2:', rho, 'with', sectors, 'boundary sector certificates.')
