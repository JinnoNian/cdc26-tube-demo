"""Exact-rational checks of the structured polygon, its limit and its failure boundary.

Only the Python standard library is needed. Output defaults to stdout.
"""
import argparse
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path


def convex_hull(points):
    points = sorted(set(points))
    if len(points) <= 1:
        return tuple(points)

    def chain(ordered):
        result = []
        for p in ordered:
            while len(result) >= 2:
                u, v = result[-2:]
                orient = (v[0]-u[0])*(p[1]-u[1]) - (v[1]-u[1])*(p[0]-u[0])
                if orient > 0:
                    break
                result.pop()
            result.append(p)
        return result[:-1]

    return tuple(chain(points) + chain(reversed(points)))


def propagate(C, a, b, delta, sigma):
    return convex_hull((a*p+b*q, -d*p+w) for p,q in C
                       for d in (0,delta) for w in (-sigma,sigma))


def paired_vertices(X, D, B, sigma):
    base = [(-X,-sigma), (B,-sigma-D), (X,-sigma-D)]
    return convex_hull(base + [(-p,-q) for p,q in base])


def closed(k, a, b, delta, sigma):
    if k == 0:
        return ((F(0),F(0)),)
    if k == 1:
        return convex_hull([(F(0),sigma),(F(0),-sigma)])

    def xmax(j):
        if j <= 1:
            return F(0)
        return b*sigma*sum(a**m for m in range(j-1))

    return paired_vertices(xmax(k), delta*xmax(k-1),
                           a*xmax(k-1)-b*(sigma + delta*xmax(k-2)),sigma)


def support(C, direction):
    return max(u*direction[0] + v*direction[1] for u,v in C)


def squared_distance_to_segment(x, u, v):
    ray = (v[0]-u[0], v[1]-u[1])
    offset = (x[0]-u[0], x[1]-u[1])
    norm_sq = ray[0]**2+ray[1]**2
    t = (max(F(0), min(F(1), (offset[0]*ray[0]+offset[1]*ray[1])/norm_sq))
         if norm_sq else F(0))
    return sum((offset[i]-t*ray[i])**2 for i in range(2))


def squared_distance_to_polygon(x, poly):
    edges = list(zip(poly, poly[1:]+poly[:1]))
    if len(poly)>=3 and all((v[0]-u[0])*(x[1]-u[1]) -
                            (v[1]-u[1])*(x[0]-u[0]) >= 0 for u,v in edges):
        return F(0)
    return min(squared_distance_to_segment(x,u,v) for u,v in edges)


def audit_case(a,b,delta,sigma,steps):
    zero = ((F(0),F(0)),)
    C = zero
    for k in range(steps+1):
        expected = closed(k,a,b,delta,sigma)
        assert C==expected, (a,b,delta,sigma,k,C,expected)
        if a>0 and b>0 and delta>0 and sigma>0:
            assert len(C)==([1,2,4][k] if k<3 else 6)
        if k<steps:
            C=propagate(C,a,b,delta,sigma)
    return steps+1


def audit_limit(a,b,delta,sigma,steps):
    X=b*sigma/(1-a)
    D=delta*X
    limit=paired_vertices(X,D,a*X-b*(sigma+D),sigma)
    assert propagate(limit,a,b,delta,sigma)==limit

    def physical(C):
        return convex_hull((p,q-p) for p,q in C)

    C=((F(0),F(0)),)
    for k in range(steps+1):
        if k==0:
            dx,dy=X,sigma+D
        elif k==1:
            dx,dy=X,D
        else:
            dx,dy=X*a**(k-1),D*a**(k-2)
        for h, target, source in ((dx**2+dy**2,limit,C),
                                   (dx**2+(dx+dy)**2,physical(limit),physical(C))):
            # Convexity reduces the directed Hausdorff squared distance to vertices.
            assert max(squared_distance_to_polygon(p,source) for p in target)==h
            assert max(squared_distance_to_polygon(p,target) for p in source)==0
        normals=[(3,2),(-2,5),(1,0),(0,-1),(1,1),(1,-1)]
        for s,t in normals:
            diff=support(limit,(s,t))-support(C,(s,t))
            assert 0<=diff<=abs(s)*dx+abs(t)*dy
            if s*t<=0:
                assert diff==abs(s)*dx+abs(t)*dy
        if k<steps:
            C=propagate(C,a,b,delta,sigma)
    return steps+1


def geometry_witness():
    a,b,delta,sigma=F(1,2),F(1),F(3,8),F(1)
    C=((F(0),F(0)),)
    for k in range(1,7):
        C=propagate(C,a,b,delta,sigma)
        if k<=5:
            assert C==closed(k,a,b,delta,sigma)
    candidate=closed(6,a,b,delta,sigma)
    seq=[(0,-1)]*3+[(delta,1)]*2+[(0,1)]
    p,q=F(0),F(0)
    path=[(p,q)]
    for d,w in seq:
        p,q=a*p+b*q,-d*p+w
        path.append((p,q))
    assert p==support(C,(1,0))==F(2)>support(candidate,(1,0))==F(31,16)
    assert len(C)==8
    return {"a":"1/2","b":"1","delta":"3/8","sigma":"1","threshold":"1/3",
            "k":6,"true_vertices":[list(map(str,v)) for v in C],
            "formula_vertices":[list(map(str,v)) for v in candidate],
            "certifying_endpoint_and_wind_word":[list(map(str,v)) for v in seq],
            "path":[list(map(str,v)) for v in path],
            "true_p_support":str(p),"formula_p_support":str(support(candidate,(1,0)))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    out=parser.parse_args().out
    finite=0
    nc=0
    limit=0
    nl=0
    # Vary correlation strength, b and sigma independently; the equality edge is included.
    for a,b,sigma,relative in product(map(F,("1/5","1/2","9/10","1","3/2","2")),
                                      map(F,("1/10","1","3/2")),
                                      map(F,("1/100","2")),map(F,("0","1/2","1"))):
        upper=2*a*a/(1+min(a,1))
        delta=relative*upper/b
        finite+=audit_case(a,b,delta,sigma,13)
        nc+=1
        if a<1 and b==1 and sigma==2:
            limit+=audit_limit(a,b,delta,sigma,13)
            nl+=1
    for params in [(F('9/10'),F('1/10'),F('1/16'),F('1/100')),
                   (F('1/2'),F(0),F(1),F(2)),
                   (F('1/2'),F(1),F(1),F(0)),
                   (F(0),F(1),F(0),F(1))]:
        finite+=audit_case(*params,30)
        nc+=1
    a,b,delta,sigma=F(0),F(1),F(2,5),F(1)
    P, Q=F(0),F(0)
    C=((F(0),F(0)),)
    for k in range(16):
        assert C==convex_hull(product((-P,P),(-Q,Q)))
        P,Q=b*Q,delta*P+sigma
        C=propagate(C,a,b,delta,sigma)
    result={"finite_cases":nc,"exact_finite_hulls":finite,
            "limit_cases":nl,"exact_limit_and_finite_comparisons":limit,
            "hausdorff_metrics":["Euclidean (p,q)","Euclidean (p,q-p)"],
            "a_zero_nonzero_delta_rectangle_checks":16,"outside_region":geometry_witness()}
    rendered=json.dumps(result,indent=2)+"\n"
    if out:
        out.write_text(rendered)
    else:
        print(rendered,end="")


if __name__=="__main__":
    main()
