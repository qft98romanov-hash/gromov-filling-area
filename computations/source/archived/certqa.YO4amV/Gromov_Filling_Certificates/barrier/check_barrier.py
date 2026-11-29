"""Rigorously enclose the finite-anchor calibration ceiling using python-flint."""
from flint import acb, arb, ctx

def ceiling(n):
    """For n >= 3 (n=2 evaluates exactly to pi**2/2)."""
    if n == 2:
        return arb.pi()**2/2
    if n < 3:
        raise ValueError("n must be at least 2")
    pi = arb.pi()
    h = pi/n
    epsilon = arb(2)**(-64)
    def deficit(s, analytic):
        a, b = s.tan(), (h-s).tan()
        root = (a*b).sqrt(analytic=analytic)
        return root - (a+b)/2 * (1 + 2*root/(a+b)).log(analytic=analytic)
    core = acb.integral(deficit, epsilon, h/2,
                        rel_tol=arb(2)**(-90), abs_tol=arb(2)**(-90),
                        depth_limit=130).real
    # D >= 0 and D <= sqrt(tan(epsilon)*tan(h)) on [0,epsilon].
    side = epsilon * (epsilon.tan() * h.tan()).sqrt()
    missing = arb(side/2, side/2)
    return 2*pi - 4*n*(core + missing)

if __name__ == "__main__":
    ctx.prec=160
    for n in (2, 3, 4, 6, 14, 28, 56, 112):
        print(n, ceiling(n))
    result = ceiling(56)
    assert arb("6.245354170367150623413") < result < arb("6.245354170367150623415")
