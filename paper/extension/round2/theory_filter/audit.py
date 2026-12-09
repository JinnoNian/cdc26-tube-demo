"""Exact algebra and separate nonlinear trajectory checks for R2 filter/shift statements."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONSTANTS = HERE.parents[2] / "sim" / "constants.json"
A, B, DELTA, SIGMA = F(9, 10), F(1, 10), F(1, 16), F(1, 100)
Q = ((4, 0), (0, F(1, 4)))


def wedge(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])


def hull(points):
    points = sorted(set(points))
    if len(points) < 3:
        return points
    def half(ordered):
        acc = []
        for point in ordered:
            while len(acc) >= 2 and wedge(acc[-2], acc[-1], point) <= 0:
                acc.pop()
            acc.append(point)
        return acc
    return half(points)[:-1] + half(points[::-1])[:-1]


def images(vertices):
    return [(A*p+B*q, -d*p+w) for p, q in vertices
            for d in (0, DELTA) for w in (-SIGMA, SIGMA)]


def inside(vertices, p):
    return all(wedge(v, vertices[(i+1) % len(vertices)], p) >= 0
               for i, v in enumerate(vertices))


def physical(pq):
    p, q = pq
    return (p, q-p)


def bilinear(a, m, b):
    return a[0]*(m[0][0]*b[0]+m[0][1]*b[1]) + a[1]*(m[1][0]*b[0]+m[1][1]*b[1])


def quad(a, m):
    return bilinear(a, m, a)


def condition_pair(z, m, vertices):
    # Canonical representatives, including the origin when the hull is a point.
    reps = (v for v in vertices if v >= (0, 0))
    return quad(z, m) + max(quad(v,m)+2*abs(bilinear(z,m,v)) for v in reps)


def condition_all(z, m, vertices):
    return max(quad((z[0]+x,z[1]+y),m) for x,y in vertices)


def exact():
    data = json.loads(CONSTANTS.read_text(), parse_float=F)
    m, rho, r = data["M"], data["rho"], data["r"]
    # Certify the scalar anchor directly on the enlarged slope interval.
    # The physical error Jacobian has columns (1,-1-d) and (1/10,-1/10).
    lmi = []
    for d in (F(0), DELTA):
        cols = ((1,-1-d), (B,-B))
        diag0 = rho**2*m[0][0]-quad(cols[0],m)
        diag1 = rho**2*m[1][1]-quad(cols[1],m)
        cross = rho**2*m[0][1]-bilinear(cols[0],m,cols[1])
        minor = diag0*diag1-cross**2
        assert diag0>0 and diag1>0 and minor>0
        lmi.append({"d":str(d),"leading_minor":float(diag0),"determinant":float(minor)})
    assert SIGMA**2*m[1][1] <= data["wbar_M"]**2
    assert rho*r+data["wbar_M"] < r
    assert data["wbar_M"]/(1-rho) <= data["eps_inf"]
    poly = [(F(0), F(0))]
    polygons = [poly]
    for _ in range(12):
        poly = hull(images(poly))
        polygons.append(poly)
    limit_reps = [(-SIGMA,-SIGMA), (F(127,16000),-F(17,1600)),
                  (SIGMA,-F(17,1600))]
    invariant = hull(limit_reps+[(-p,-q) for p,q in limit_reps])
    assert len(invariant)==6 and inside(invariant,(0,0))
    assert all(inside(invariant,u) for u in images(invariant))
    assert hull(images(invariant))==invariant
    max_m_sq = max(quad(physical(v),m) for v in invariant)
    norm_up = F("0.00882")
    assert max_m_sq < norm_up**2 < ((1-rho)*r)**2
    cap_up=F(".04822")
    assert SIGMA**2*m[1][1] < ((1-rho)*cap_up)**2
    det=m[0][0]*m[1][1]-m[0][1]**2
    inv=((m[1][1]/det,-m[0][1]/det),(-m[1][0]/det,m[0][0]/det))
    L2=max(quad((a,b),inv) for a in (-4,4) for b in (-1,1))
    h_lower = 1-r*r*(4*inv[0][0]+inv[1][1]/4)
    assert h_lower > 0 and h_lower**2 > L2*cap_up**2
    bounds=[(.5,inv[0][0]),(2,inv[1][1]),(10,quad((-15,-11),inv))]
    assert all((r+cap_up)**2*support_sq < F(limit)**2 for limit,support_sq in bounds)
    check_counts={}
    for k in (0,1,2,3,6,10):
        verts=[physical(v) for v in polygons[k]]
        restrict=max(s*x+t*y for s in (-4,4) for t in (-1,1) for x,y in verts)
        strict=0
        for i,j in itertools.product(range(-10,11),range(-8,9)):
            z=(F(i,20), F(j,4))
            s2=condition_pair(z,Q,verts)
            assert s2==condition_all(z,Q,verts)
            if not all(abs(z[0]+x)<=F(1,2) and abs(z[1]+y)<=2 for x,y in verts):
                continue
            assert s2<=quad(z,Q)+restrict
            strict += int(s2<=1<quad(z,Q)+restrict)
        check_counts[k]={"vertices":len(verts),"representatives":sum(v>=(0,0) for v in verts),
                         "centers_tested":21*17,"S2_only_with_common_domain":strict}
    z=(F(499,1000),F(0))
    vs=[physical(v) for v in polygons[1]]
    one_s1=quad(z,Q)+SIGMA
    one_s2=condition_pair(z,Q,vs)
    assert one_s2<1<one_s1
    z=(F(3,25),F(0))
    eta10_lower=SIGMA*F(47,100)*sum(rho**i for i in range(10))
    assert (F(47,100))**2<m[1][1] and (r-eta10_lower)**2<quad(z,m)
    exact_terminal=condition_pair(z,m,[physical(v) for v in polygons[10]])
    assert exact_terminal<r*r
    gap=(1-rho)*r-norm_up
    return {"outward_delta":str(DELTA),"anchor_endpoint_minors":lmi,"degenerate_and_domain_checked":check_counts,
            "strict_stage_witness":{"k":1,"z":["499/1000","0"],"S1_lhs":str(one_s1),"S2_lhs":str(one_s2)},
            "optional_terminal":{"invariant_vertices_pq":[[str(u) for u in v] for v in invariant],
                "endpoint_and_disturbance_images_checked":len(images(invariant)),
                "max_M_norm_squared_exact":str(max_m_sq),"max_M_norm":math.sqrt(float(max_m_sq)),
                "uniform_ratio_slack_in_M_radius_lower":float(gap),"h_lower_on_XR":float(h_lower),
                "anchor_stage_barrier_margin_upper":math.sqrt(float(L2))*float(cap_up),
                "strict_terminal_witness_k":10,"z":["3/25","0"],"T2_worst_norm":math.sqrt(float(exact_terminal)),
                "T1_norm_plus_eta_lower":math.sqrt(float(quad(z,m)))+float(eta10_lower),"r":float(r)}}


def numerical_paths():
    # Enumerate true sine trajectories. This is an implementation check, independent of the proof.
    # Nominal/effective terminal inputs agree as maps, including beyond the initial horizon.
    z=(.06,0.)
    paths=[z]
    vtx=[(F(0),F(0))]
    largest_edge_error=0.
    largest_apply_error=0.
    smallest_domain_slack=float("inf")
    def step(x,u,w):
        t,o=x
        return t+.1*o, o+.1*(5*math.sin(t)+u)+w
    for age in range(1,13):
        vtx=hull(images(vtx))
        vertices=[(float(p),float(q)) for p,q in vtx]
        v=-15*z[0]-11*z[1]
        znext=step(z,v,0.)
        successors=[]
        for x in paths:
            u=v-15*(x[0]-z[0])-11*(x[1]-z[1])
            largest_apply_error=max(largest_apply_error,abs(u-(-15*x[0]-11*x[1])))
            for w in (-.01,.01):
                y=step(x,u,w)
                p=y[0]-znext[0]
                q=p+y[1]-znext[1]
                if age==1:
                    assert abs(p)<1e-15 and abs(q)<=.01+1e-15
                else:
                    for j,a in enumerate(vertices):
                        b=vertices[(j+1)%len(vertices)]
                        err=-wedge(a,b,(p,q))/math.dist(a,b)
                        largest_edge_error=max(largest_edge_error,err)
                smallest_domain_slack=min(smallest_domain_slack,.5-abs(y[0]),2-abs(y[1]))
                assert quad(y,((4,0),(0,.25)))<1 and abs(u)<10
                successors.append(y)
        paths=successors
        z=znext
    assert largest_edge_error<1e-12 and largest_apply_error<1e-12 and smallest_domain_slack>0
    return {"source":"nonlinear sampled sine dynamics at nominal and actual state; every disturbance sign",
            "initial_common_state":[.06,0.],"nominal_terminal_law":"K z","ages":12,
            "initial_plan_horizon_for_interpretation":4,"transitions":2**13-2,"leaves":len(paths),
            "max_distance_outside_oriented_polygon_faces":largest_edge_error,
            "max_abs_Kx_minus_saved_action":largest_apply_error,
            "minimum_axis_domain_slack":smallest_domain_slack}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    out={"constants_sha256":hashlib.sha256(CONSTANTS.read_bytes()).hexdigest(),"exact_rational":exact(),
         "finite_precision_trajectory_checks":numerical_paths()}
    content=json.dumps(out,indent=2)+"\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(content)
    else:
        print(content,end="")


if __name__=="__main__":
    main()
