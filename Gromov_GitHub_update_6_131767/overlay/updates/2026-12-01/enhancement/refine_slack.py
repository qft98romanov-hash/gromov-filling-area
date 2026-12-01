"""Use the exact unused phase budget to improve the midpoint column.

If beta(B(c)) <= b < 1, adding delta with ||delta||_1 = 1-b keeps
beta(B(c+delta)) <= 1.  Choose delta_0 = -(1-b)/2 and
delta_1 = (1-b)/2, maximizing (-1,1,...,1).delta for this l1 budget.
The parent phase certificate must be verified, not merely its stored log.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'enhancement/phase_certificate_7_q.json'


def maximum_budget(doc):
    """Exact budget calculation; structural/PSD checks are in certify_phase."""
    q = doc['Q']
    vals = []
    for leaf in doc['leaves']:
        assert len(leaf['path']) == len(leaf['t'])
        cuts = [1306 if x % 2 else 923 for x in leaf['path']]
        vals.append(F(1000 * sum(leaf['d']) - sum(t*k for t,k in zip(leaf['t'], cuts)), 1000*q))
    return max(vals)


def make(doc):
    b = maximum_budget(doc)
    epsilon = 1-b
    assert epsilon > 0
    c = [F(x, doc['Q']) for x in doc['c']]
    delta = [-epsilon/2, epsilon/2] + [F(0)]*94
    refined = [x+y for x,y in zip(c,delta)]
    q = math.lcm(*(x.denominator for x in refined))
    return {
        'schema': 'midpoint-slack-refinement-v1',
        'parent_file': 'phase_certificate_7_q.json',
        'parent_sha256': hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        'n': 96,
        'source_commit': doc['source_commit'],
        'source_profile': doc['source_profile'],
        'norm_denominator': doc['norm_denominator'],
        'weight_numerators': doc['weight_numerators'],
        'Q': q,
        'c': [int(x*q) for x in refined],
        'parent_norm_bound': str(b),
        'epsilon': str(epsilon),
        'delta': [str(x) for x in delta],
        'proof': 'triangle inequality and exact star norm beta([[0,-delta],[delta^T,0]]) = sum(abs(delta_i))'
    }


def verify(doc, parent, verified_parent_result):
    assert verified_parent_result['passed']
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest() == doc['parent_sha256']
    for key in ['n', 'source_commit', 'source_profile', 'norm_denominator', 'weight_numerators']:
        assert doc[key] == parent[key]
    b = maximum_budget(parent)
    assert b == F(verified_parent_result['max_conditional_budget']) == F(doc['parent_norm_bound'])
    epsilon = 1-b
    assert epsilon > 0 and epsilon == F(doc['epsilon'])
    delta = [F(x) for x in doc['delta']]
    assert len(delta) == 96 and sum(abs(x) for x in delta) == epsilon
    assert sum(delta)-2*delta[0] == epsilon
    refined = [F(x, doc['Q']) for x in doc['c']]
    assert refined == [F(x, parent['Q'])+y for x,y in zip(parent['c'], delta)]
    score = sum(refined)-2*refined[0]
    gain = score / 192
    total = F(2395288871, 3855931392) + gain
    assert total == F(160766328219326258341, 258767175379058688000)
    return {
        'passed': True,
        'parent_phase_leaves': verified_parent_result['leaves'],
        'parent_norm_bound': str(b),
        'exact_norm_increment': str(epsilon),
        'resulting_norm_bound': '1',
        'score': str(score),
        'gain_pi_squared': str(gain),
        'bound_pi_squared': str(total),
        'bound_decimal_approx': float(total)*math.pi**2,
        'gain_decimal_approx': float(gain)*math.pi**2,
        'scope': 'fixed Elliott base plus midpoint columns; requires 192 antipodal pairs'
    }


if __name__ == '__main__':
    from certify_phase import verify as verify_phase
    parent = json.loads(PARENT.read_text())
    parent_result = verify_phase(parent)
    target = ROOT / 'enhancement/refined_certificate.json'
    if len(sys.argv)>1 and sys.argv[1] == 'create':
        doc = make(parent)
        target.write_text(json.dumps(doc, indent=2)+'\n')
    else:
        doc = json.loads(target.read_text())
    result = verify(doc, parent, parent_result)
    result['certificate_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_name('refined_checked.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
