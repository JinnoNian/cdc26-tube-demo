"""Closed-form fresh-start reachability for the paper's uncertain-slope error model.

Each polygon is generated independently by exact rational convex hulls and
by the proved three-pair vertex expression in HEXAGON.md.
"""
from fractions import Fraction as F
import json
import math
import sys

sys.dont_write_bytecode = True
from check_pendulum_bank import CLOW, DIRECTIONS, hull

A, B, W = F(9,10), F(1,10), F(1,100)


def closed_vertices(k, delta):
    if k == 0:
        return [(F(0),F(0))]
    if k == 1:
        return [(F(0),-W),(F(0),W)]
    def xmax(index):
        if index <= 1:
            return F(0)
        return B*W*(1-A**(index-1))/(1-A)
    x = xmax(k)
    extra = delta*xmax(k-1)
    mid = A*xmax(k-1)-B*(W+delta*xmax(k-2))
    points = [(-x,-W),(mid,-W-extra),(x,-W-extra)]
    return hull(points+[(-p,-q) for p,q in points])


def physical_offsets(vertices):
    supports = [max((a-b)*p+b*q for p,q in vertices) for a,b in DIRECTIONS]
    return [float(t) for t in supports[:3]+[max(supports[3:])]]


def verify(c_lower, n):
    # Use integer lifts as an independent iterative set engine; only compare
    # the exact normalized vertices after each geometry update.
    delta = (1-c_lower)/2
    assert B*delta<A and B*delta<A*(2*A-B*delta)
    scale = math.lcm(10, delta.denominator)
    di = int(scale*delta)
    stage_den = 100
    V = [(0,0)]
    for k in range(n+1):
        expected = sorted(closed_vertices(k,delta))
        assert expected == sorted((F(p,stage_den),F(q,stage_den)) for p,q in V), k
        if k == n:
            break
        stage_den *= scale
        wind = stage_den//100
        V = hull([(9*(scale//10)*p+(scale//10)*q,-d*p+sign*wind)
                  for p,q in V for d in (0,di) for sign in (-1,1)])
    X = B*W/(1-A)
    D = delta*X
    mid = A*X-B*(W+D)
    pts = [(-X,-W),(mid,-W-D),(X,-W-D)]
    limit = pts + [(-p,-q) for p,q in pts]
    return {"verified_stages_including_zero": n+1, "cos_lower_rational":str(c_lower),
            "N10_offsets":physical_offsets(closed_vertices(10,delta)),
            "N20_offsets":physical_offsets(closed_vertices(20,delta)),
            "limit_offsets":physical_offsets(limit),
            "limit_vertex_pairs_in_p_q":[[float(p),float(q)] for p,q in pts]}


if __name__ == '__main__':
    print(json.dumps({"channels":["theta","omega","K e","barrier"],
                      "taylor_enclosure":verify(CLOW, 100),
                      "simpler_larger_enclosure":verify(F(7,8), 100)}, indent=2))
