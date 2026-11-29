"""Reconstruct all geometric weights in Tang (5.12) using only the printed grids.

Lengths are stored in units of 1/8. The shoelace sum is then 128 times
ordinary area. Polygon intersections and all acceptance tests are integer.
"""
from collections import defaultdict
from fractions import Fraction

SCALE = 8


def grids():
    base = set(range(-32, 33, 8))
    for point in (36, 40, 42, 44, 46, 48, 50, 52, 54, 56):
        base.update((point, -point))
    middle = {2 * point for point in base} | set(range(-112, 113, 8))
    fine = set(range(-224, 225, 8))
    return [(14, sorted(base)), (28, sorted(middle)), (56, sorted(fine))]


def clip(polygon, a, b, limit):
    """Clip by a*x+b*y <= limit; all possible vertices are on the eighth-grid."""
    if not polygon:
        return []
    result = []
    x, y = polygon[-1]
    residual = a * x + b * y - limit
    for xx, yy in polygon:
        next_residual = a * xx + b * yy - limit
        if (residual > 0) != (next_residual > 0):
            denominator = residual - next_residual
            dx, remainder_x = divmod(residual * (xx - x), denominator)
            dy, remainder_y = divmod(residual * (yy - y), denominator)
            assert remainder_x == remainder_y == 0
            result.append((x + dx, y + dy))
        if next_residual <= 0:
            result.append((xx, yy))
        x, y, residual = xx, yy, next_residual
    return result


def rectangle_intersection(n, k, lo, hi, bottom, top):
    polygon = [(lo, bottom), (hi, bottom), (hi, top), (lo, top)]
    for a, b, limit in ((1, -1, k), (-1, 1, k), (1, 1, n-k), (-1, -1, n-k)):
        polygon = clip(polygon, a, b, SCALE * limit)
        if not polygon:
            return 0
    return sum(x * yy - xx * y for (x, y), (xx, yy)
               in zip(polygon, polygon[1:] + polygon[:1]))


def key(n, k, u, v, count):
    ub, vb = count - 1 - u, count - 1 - v
    return min((k,u,v), (k,v,u), (k,ub,vb), (k,vb,ub),
               (n-k,v,ub), (n-k,ub,v), (n-k,u,vb), (n-k,vb,u))


def geometric_weights(n, grid):
    intervals = list(zip(grid, grid[1:]))
    weights = defaultdict(int)
    twice_square_scale = 2 * SCALE**2
    for k in range(1, n):
        total = 0
        for u, (lo, hi) in enumerate(intervals):
            for v, (bottom, top) in enumerate(intervals):
                area_units = rectangle_intersection(n, k, lo, hi, bottom, top)
                assert area_units >= 0
                if area_units:
                    index = key(n, k, u, v, len(intervals))
                    weights[index] += (n - k) * area_units
                    total += area_units
        # Exact area of the rectangle in the original coordinates.
        assert total == twice_square_scale * 2 * k * (n - k)
    total_weight = Fraction(sum(weights.values()), twice_square_scale)
    assert total_weight == Fraction(n*n * (n*n - 1), 6)
    return weights, total_weight


if __name__ == "__main__":
    for n, grid in grids():
        weights, total = geometric_weights(n, grid)
        assert len(weights) == {14: 346, 28: 1382, 56: 8092}[n]
        print(f"n={n}: {len(weights)} nonzero class weights; sum(m)={total}")
