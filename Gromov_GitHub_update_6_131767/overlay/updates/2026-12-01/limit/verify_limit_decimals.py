"""Exact rational enclosures for displayed construction ceilings.

Uses the alternating arctangent series and Machin's identity. No floating
arithmetic, external packages, or numerical optimization are used.
"""
from pathlib import Path
from fractions import Fraction as F
import json
from verify_full_column_upper import verify as verify_column_upper

ROOT=Path(__file__).resolve().parent

def atan_bounds(q, terms=64):
    assert terms%2==0
    lower=sum((F(1,(2*k+1)*q**(2*k+1)) if k%2==0 else -F(1,(2*k+1)*q**(2*k+1))) for k in range(terms))
    upper=lower+F(1,(2*terms+1)*q**(2*terms+1))
    return lower,upper

def decimal_enclosure(low,high,places=40):
    scale=10**places
    a=(low.numerator*scale)//low.denominator
    b=(high.numerator*scale+high.denominator-1)//high.denominator
    def fmt(i):
        x=str(i).rjust(places+1,'0')
        return x[:-places]+'.'+x[-places:]
    return [fmt(a),fmt(b)]

def main():
    a,b=atan_bounds(5);c,d=atan_bounds(239)
    pi_low=16*a-4*d;pi_high=16*b-4*c
    assert F('3.1415926535897932384626433832795028841971')<pi_low<pi_high<F('3.1415926535897932384626433832795028841972')
    U=verify_column_upper(ROOT/'full_column_upper_refined_exact.json')
    base=F(2395288871,3855931392)
    coefficients={'linear':base+U/192,'absolute':base+(1+U)/384}
    assert coefficients['absolute']==F(400950827567704211817948157395088228915817739,642655232001285310464000642655232000000000000)
    output={'score_upper_exact':str(U),'score_upper_decimal_interval':decimal_enclosure(U,U),'ceilings':{}}
    for key,r in coefficients.items():
        low=r*pi_low**2;high=r*pi_high**2
        bound=F('6.132876') if key=='linear' else F('6.157619')
        assert high<bound
        output['ceilings'][key]={'coefficient_of_pi_squared':str(r),'decimal_interval':decimal_enclosure(low,high),'strict_display_bound':str(bound)}
        print(key,output['ceilings'][key]['decimal_interval'])
    stored=json.loads((ROOT/'derived_upper_limits.json').read_text(encoding='utf-8'))
    assert output==stored, 'Stored decimal enclosures differ from exact recomputation'
    print('Verified strict ceilings: linear < 6.132876; absolute < 6.157619.')

if __name__=='__main__':main()
