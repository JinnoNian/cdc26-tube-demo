"""Independent outward-rounded metric and exact rational polygon certificates."""
import csv
from fractions import Fraction as F
import hashlib
import io
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from exact_checks import bilinear, det, edge_checks, rational_input

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'pendulum' / 'data'
DIRECTIONS = ((1, 0), (0, 1), (-15, -11), (4, 1), (4, -1))
CHANNELS = ('theta', 'omega', 'input', 'barrier')
SCALE = 10**14
# Truncating the alternating cos(1/2) series after a negative term is a lower bound.
CLOW = sum(F((-1)**j, 2**(2*j)*math.factorial(2*j)) for j in range(8))


def round_up(x):
    return F(-((-x.numerator*SCALE) // x.denominator), SCALE)


def sqrt_up(x):
    floor = math.isqrt(x.numerator * SCALE**2 // x.denominator)
    return F(floor + (floor**2 * x.denominator < x.numerator * SCALE**2), SCALE)


def bank_factors(metrics):
    factors, w = [], []
    for m in metrics:
        assert m[0][1] == m[1][0] and m[0][0] > 0 and det(m) > 0
        # All three selected metrics share the worst barrier-gradient orientation.
        assert m[0][1] >= 0
        mi = [[m[1][1]/det(m), -m[0][1]/det(m)], [-m[1][0]/det(m), m[0][0]/det(m)]]
        row = [sqrt_up(bilinear(a, mi, a)) for a in DIRECTIONS]
        factors.append(row[:3]+[max(row[3:])])
        w.append(sqrt_up(m[1][1]/10000))
    return factors, w


def metric_rows(indices, g, w, factors, horizon, cross):
    p = {r: F(0) for r in indices}
    rows = []
    for k in range(horizon+1):
        rows.append([round_up(min(p[r]*factors[r][i] for r in indices)) for i in range(4)])
        p = {r: round_up(w[r] + min(g[r][s]*p[s] for s in (indices if cross else (r,))))
             for r in indices}
    return rows


def turn(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def hull(points):
    points = sorted(set(points))
    if len(points) < 3:
        return points
    halves = []
    for seq in (points, reversed(points)):
        h = []
        for p in seq:
            while len(h)>1 and turn(h[-2],h[-1],p)<=0:
                h.pop()
            h.append(p)
        halves.extend(h[:-1])
    return halves


def polygon_rows(horizon):
    # At k the actual denominator is 100*scale**k. Polygon hulls use integers
    # exactly; extensions over a common slope and w interval are convexified.
    scale = math.lcm(10, 2*CLOW.denominator)
    left = scale*(CLOW/2-F(3,2))
    assert left.denominator == 1
    left = int(left)
    d = 1
    vertices = [(0,0)]
    counts, rows = [], []
    for k in range(horizon+1):
        support = [F(max(x*a+y*b for x,y in vertices),100*d) for a,b in DIRECTIONS]
        rows.append(support[:3]+[max(support[3:])])
        counts.append(len(vertices))
        if k == horizon:
            break
        d *= scale
        vertices = hull([(scale*x+scale//10*y, t*x-scale//10*y+sign*d)
                         for x,y in vertices for t in (left,-scale) for sign in (-1,1)])
    return rows, counts


def run():
    design = rational_input(DATA/'design.json')
    metrics = [[[F(x) for x in row] for row in m] for m in design['metrics']]
    g = [[F(x) for x in row] for row in design['gamma']]
    assert F(design['W_velocity']) == F(1,100)
    cert = [edge_checks(mr, ms, g[r][s], c)
            for r,mr in enumerate(metrics) for s,ms in enumerate(metrics) for c in (CLOW,F(1))]
    factors,w = bank_factors(metrics)
    n = max(design['horizons'])
    all_metrics = tuple(range(len(metrics)))
    tables = {
        "original": metric_rows((0,),g,w,factors,n,False),
        "retuned": metric_rows((1,),g,w,factors,n,False),
        "independent": metric_rows(all_metrics,g,w,factors,n,False),
        "cross": metric_rows(all_metrics,g,w,factors,n,True)}
    tables["polygon"], counts = polygon_rows(n)
    original_rows = list(csv.DictReader((DATA/'margins.csv').open()))
    diffs = {}
    for method, tab in tables.items():
        vals = []
        for row in original_rows:
            if row['method'] != method:
                continue
            vals.extend(tab[int(row['k'])][j]-F(row[c]) for j,c in enumerate(CHANNELS))
        assert len(vals) == 4*(n+1)
        diffs[method] = dict(certificate_minus_numerical_min=float(min(vals)),
                             certificate_minus_numerical_max=float(max(vals)))
    for k in range(n+1):
        assert all(v<=u for v,u in zip(tables["polygon"][k],tables["cross"][k]))
    # Archive conservative presentation with exact integer numerator and common scale.
    csv_out = io.StringIO()
    wr = csv.writer(csv_out, lineterminator='\n')
    wr.writerow(['method','k']+[col+'_times_1e14' for col in CHANNELS])
    for method, tab in tables.items():
        for k, row in enumerate(tab):
            wr.writerow([method,k]+[int(round_up(v)*SCALE) for v in row])
    content = csv_out.getvalue().encode()
    (HERE/'certified_margins.csv').write_bytes(content)
    summary = dict(exact_cosine_lower=str(CLOW), number_of_vertex_LMIs=len(cert),
                   min_positive_LMI_leading_minor=min(t['leading_minor']['decimal'] for t in cert),
                   min_positive_LMI_determinant=min(t['determinant']['decimal'] for t in cert),
                   w_upper_exact=[str(v) for v in w], rational_polygon_vertex_counts=counts,
                   seed="none", common_worst_gradient_direction=[4,-1],
                   margin_csv_divisor=SCALE, checked_stages=n+1,
                   certificate_minus_original_numerical_differences=diffs,
                   csv_sha256=hashlib.sha256(content).hexdigest())
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
