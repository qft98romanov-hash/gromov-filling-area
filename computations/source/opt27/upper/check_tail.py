"""Rigorous total bound after the first midpoint correction and all subsequent dyadic corrections."""
from fractions import Fraction as Q
from pathlib import Path
import sys
from check_full import stream_certificate

def main(path):
 header,rows=stream_certificate(Path(path));assert header.get('extra_cap') is True
 coefficient=Q(header['exact']);upper_pi=Q(355,113);lower_root=Q(1732050807,10**9)
 assert lower_root**2<3
 upper=upper_pi**2*(coefficient+1/(112*lower_root))
 print('upper bound for all further dyadic corrections', upper, 'decimal',float(upper),'below 6.2',upper<Q(31,5))
if __name__=='__main__':main(sys.argv[1])
