"""Replay registered S2T1 dropout using stored measurements and an independent hull."""
import argparse
import csv
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

from audit import A, B, CONSTANTS, SIGMA, hull, physical, quad, wedge

HERE = Path(__file__).resolve().parent
K = (-15, -11)
APPROACH = (-30, -14)
TOL = 2e-11


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def nominal(z, u):
    return (z[0]+0.1*z[1], z[1]+0.1*(5*math.sin(z[0])+u))


def distance_excess(e, polygon):
    """Positive outside distance to a face, with explicit point and segment cases."""
    if len(polygon) == 1:
        return math.dist(e, polygon[0])
    if len(polygon) == 2:
        a, b = polygon
        chord = (b[0]-a[0], b[1]-a[1])
        f = max(0.0, min(1.0, dot((e[0]-a[0], e[1]-a[1]), chord)/dot(chord,chord)))
        return math.dist(e, (a[0]+f*chord[0], a[1]+f*chord[1]))
    faces = zip(polygon, polygon[1:]+polygon[:1])
    return max(-wedge(a,b,e)/math.dist(a,b) for a,b in faces)


def audit(log_path):
    with log_path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 150 and {row["method"] for row in rows} == {"S2T1"}
    c = json.loads(CONSTANTS.read_text())
    M, r, rho = c["M"], c["r"], c["rho"]
    N = int(rows[0]["N"])
    cap_age = N+max(int(row["age"]) for row in rows)
    etas = [0.0]
    # This lower Taylor polynomial at 1/2 independently encloses the secant interval.
    cosine_lower = sum(F((-1)**j, (2**(2*j))*math.factorial(2*j)) for j in range(8))
    dmax = (1-cosine_lower)/2
    poly = [(F(0),F(0))]
    polygons = []
    for k in range(cap_age+1):
        polygons.append([tuple(map(float, physical(v))) for v in poly])
        poly=hull((A*p+B*q, -d*p+w) for p,q in poly for d in (0,dmax) for w in (-SIGMA,SIGMA))
        etas.append(rho*etas[-1]+c["wbar_M"])
    minimum = {"stage_quadratic": math.inf, "stage_domain": math.inf,
               "stage_input": math.inf, "age_indexed_terminal": math.inf}
    max_center_err = max_input_err = max_age_excess = 0.0
    min_tail_error = math.inf
    modes = {}
    birth = None
    first_handoff = None
    for t, row in enumerate(rows):
        assert int(row["t"]) == t
        age, mode = int(row["age"]), row["mode"]
        x=(float(row["theta"]),float(row["omega"]))
        if mode == "fresh":
            assert age==0
            birth=t
            centers, controls = [x], []
            for j in range(cap_age):
                z=centers[-1]
                if j==0:
                    u=float(row["nominal_input"])
                elif j<N:
                    gain=K if quad(z,M)<=c["r_ZfP"]**2 else APPROACH
                    limit=10-c["g"][0]*etas[j]
                    u=max(-limit, min(limit, dot(z,gain)))
                else:
                    u=dot(K,z)
                controls.append(u)
                centers.append(nominal(z,u))
        assert birth is not None and int(row["birth"])==birth and t-birth==age
        assert mode in ("fresh","tail","terminal") and ((age>=N)==(mode=="terminal"))
        modes[mode]=modes.get(mode,0)+1
        z=centers[age]
        e=(x[0]-z[0],x[1]-z[1])
        max_age_excess=max(max_age_excess,distance_excess(e,polygons[age]))
        if mode!="terminal":
            reported=(float(row["center_theta"]),float(row["center_omega"]))
            max_center_err=max(max_center_err,math.dist(z,reported))
            max_input_err=max(max_input_err,abs(controls[age]-float(row["nominal_input"])))
        if mode=="tail":
            min_tail_error=min(min_tail_error,math.dist(x,z))
        if mode=="terminal":
            assert quad(x,M)<=r*r+TOL
            if first_handoff is None:
                first_handoff={"t":t,"age":age,"endpoint_center":z,"measured":x,
                               "measured_M_norm":math.sqrt(quad(x,M)),"terminal_radius":r}
        applied=controls[age]+dot(K,e)
        max_input_err=max(max_input_err,abs(applied-float(row["raw_applied"])),
                          abs(applied-float(row["applied"])))
        out=nominal(x,applied)
        observed_next=(float(row["theta_next"]),float(row["omega_next"]))
        assert math.dist((out[0],out[1]+float(row["w"])),observed_next)<TOL
        for j in range(age,age+N+1):
            z=centers[j]
            for u,v in polygons[j]:
                y=(z[0]+u,z[1]+v)
                minimum["stage_domain"]=min(minimum["stage_domain"],.5-abs(y[0]),2-abs(y[1]))
                if j>age:
                    minimum["stage_quadratic"]=min(minimum["stage_quadratic"],1-4*y[0]**2-.25*y[1]**2)
                if j<age+N:
                    minimum["stage_input"]=min(minimum["stage_input"],10-abs(controls[j]+dot(K,(u,v))))
        end=age+N
        minimum["age_indexed_terminal"]=min(minimum["age_indexed_terminal"],
                                            r-etas[end]-math.sqrt(quad(centers[end],M)))
    assert all(v>=-TOL for v in minimum.values())
    assert first_handoff is not None and min_tail_error>0 and max_age_excess<TOL
    assert max_center_err<TOL and max_input_err<TOL
    return {"log_file":log_path.name,"source_sha256":hashlib.sha256(log_path.read_bytes()).hexdigest(),
            "seed":int(rows[0]["seed"]),"length":len(rows),"horizon":N,"modes":modes,
            "independently_reconstructed_length_N_shifted_sequences":len(rows),
            "largest_total_age_in_future_checks":cap_age,
            "max_positive_physical_C_age_face_excess":max_age_excess,
            "max_center_replay_error":max_center_err,"max_action_replay_error":max_input_err,
            "minimum_nonzero_center_error_across_all_inherited_tail_steps":min_tail_error,
            "minimum_slacks_over_fresh_and_virtually_shifted_plans":minimum,
            "first_terminal_measured_handoff":first_handoff}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log",type=Path,default=HERE.parent/"experiment/data/stress.csv")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    rendered=json.dumps(audit(args.log),indent=2)+"\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(rendered)
    else:
        print(rendered,end="")
