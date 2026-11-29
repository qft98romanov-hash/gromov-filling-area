"""Rational two-sided enclosure of pi using Machin's identity."""
from fractions import Fraction
def pi_bounds():
    def atan(q):
        n=14
        lo=sum(((-1)**j*Fraction(1,(2*j+1)*q**(2*j+1)) for j in range(n)),Fraction(0))
        return lo,lo+Fraction(1,(2*n+1)*q**(2*n+1))
    a,b=atan(5);c,d=atan(239)
    return 16*a-4*d,16*b-4*c
