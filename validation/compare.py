"""Exact comparisons for the README, with rational two-sided bounds for pi."""
import json
import sys
from fractions import Fraction
from pathlib import Path

def main(certificate_folder):
    folder = Path(certificate_folder).resolve()
    sys.path.insert(0, str(folder))
    from pi_bounds import pi_bounds
    data = json.loads((folder / 'results.json').read_text())
    lower, upper = pi_bounds()
    rho = Fraction(data['lower'])
    delta = rho - Fraction(data['tang_theorem_1_1'])
    assert delta > 0
    assert Fraction('6.10089340271818028') < rho*lower**2 <= rho*upper**2 < Fraction('6.10089340271818029')
    assert Fraction('0.03518061301414306') < delta*lower**2 <= delta*upper**2 < Fraction('0.03518061301414307')
    ceiling = Fraction(data['upper_dyadic'])
    assert ceiling * upper**2 < Fraction('6.169429')
    for k, count in enumerate(data['matrices']):
        spec = json.loads((folder / f'bulk-L{k}.json').read_text())
        assert len(spec['d']) == count
    assert sum(data['matrices']) == 170018
    print('6.10089340271818028 < certified area constant < 6.10089340271818029')
    print('0.03518061301414306 < improvement over Tang < 0.03518061301414307')
    print('Upper for the specified dyadic family < 6.169429')
    print('Checked counts of bulk matrices: 125788 + 29640 + 14590 = 170018')

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    main(sys.argv[1])
