"""Rational unit-circle arcs obtained by the tangent half-angle parametrization."""
from fractions import Fraction as F

def advance(state,pair,index):
    out=state.copy()
    if pair in state:
        k,l,h=state[pair];m=(l+h)/2
        assert index in (0,1)
        out[pair]=(k,l,m) if index==0 else (k,m,h)
    else:
        assert index in range(8)
        k,b=divmod(index,2)
        out[pair]=(k,F(2,5) if b else F(0), F(1) if b else F(2,5))
    return out

def unit(k,t):
    a=(1-t*t)/(1+t*t);b=2*t/(1+t*t)
    return ((a,b),(-b,a),(-a,-b),(b,-a))[k]

def term(arc):
    k,l,h=arc;x,y=unit(k,l);u,v=unit(k,h)
    return (x+u)/2,(y+v)/2,(1+x*u+y*v)/2

def terms_for(state):
    return [(*ij,*term(arc)) for ij,arc in sorted(state.items())]
