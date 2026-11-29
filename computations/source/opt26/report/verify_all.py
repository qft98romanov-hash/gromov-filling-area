"""Run with Python 3.10+ (assertions enabled) from an extracted archive."""
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'oriented'))
from verify import verify as check_base
from verify_branch import verify as check_cap
from check_dual import check as check_312
from check_cap_dual import check as check_368
from verify_two_atoms import check as check_fixed
from check_ancestor import check_child

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run Python without -O: verification uses assertions.')
    spec = json.loads((ROOT/'results.json').read_text())
    base = ROOT/'optimized-L2.json'
    print('Base hierarchy',flush=True)
    assert check_base(base) == Fraction(spec['base'])
    print('Boundary correction',flush=True)
    count, _, lower = check_cap(base, ROOT/'lower_cap.json')
    assert lower == Fraction(spec['midpoint_lower']) and count == spec['sectors']
    print('verified', count, 'sectors, lower bound / pi^2 =', lower,flush=True)
    child=check_child()
    assert child==Fraction(spec['lower'])
    print('Second-depth sector matrices verified, lower bound / pi^2 =',child,flush=True)
    print('Dual upper bounds',flush=True)
    assert check_312(ROOT/'upper312.json') == Fraction(spec['upper312'])
    assert check_368(ROOT/'upper368.json') == Fraction(spec['upper368'])
    fixed = json.loads((ROOT/'fixed_base_upper.json').read_text())
    assert check_fixed(base, ROOT/'fixed_base_upper.json')[1] == Fraction(fixed['rho'])
    tail = Fraction(spec['upper368']) + Fraction(1,112)
    assert tail == Fraction(spec['upper_tree']) and tail*Fraction(355,113)**2 < Fraction(620,100)
    assert Fraction(spec['upper368']) < Fraction(spec['tang'])
    print('All exact checks passed.',flush=True)
