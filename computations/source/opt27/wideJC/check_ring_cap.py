"""Combine a verified widened bulk certificate with an exact phase-cap tree.

Usage: python check_ring_cap.py WIDTH_DIRECTORY BASE_L2_JSON CAP_JSON.
Run check_width.py to check the widened bulk. The pure matrix matching and
the full phase tree are independently verified here.
"""
from pathlib import Path
from fractions import Fraction
from itertools import combinations
from bisect import bisect_right
import json,sys
import numpy as np
from verify_branch import verify, get_boundary, key, geometric_weights

def run(width_path,base_path,cap_path):
    width_path=Path(width_path)
    doc=json.loads((width_path/'width-level2.json').read_text())
    raw=np.load(width_path/'width-level2.npz')['p'].tolist()
    old,old_raw=get_boundary(base_path)
    n=doc['n'];g=doc['grid'];nt=doc['T'];ot=old['T']
    assert n==old['n']==56 and g==old['grid'] and nt>=ot>0
    cells=[bisect_right(g,4*n-abs(8*i-4))-1 for i in range(n)]
    ix={k:p for p,k in enumerate(sorted(geometric_weights(n,g)[0]))}
    new=[raw[ix[key(n,j-i,cells[i],cells[j],len(g)-1)]] for i,j in combinations(range(n),2)]
    assert new==old_raw
    leaves,add,whole=verify(base_path,cap_path)
    scale=Fraction(ot,nt)
    bulk=Fraction(doc['rho'])
    result=bulk+scale*(whole-Fraction(old['rho']))
    assert whole-Fraction(old['rho'])==add/(2*n)
    print('phase tree',leaves,'sectors; transfer scale',scale)
    print('exact lower bound',result,'times pi squared')
    return result

if __name__=='__main__':run(*sys.argv[1:])
