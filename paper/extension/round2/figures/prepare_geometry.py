"""Archive rational pendulum polygon coordinates and quadratic stage-test readouts."""
import argparse
import csv
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R1 = HERE.parent.parent / "round1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(R1 / "theory"))
from hexagon import A, B, W, CLOW, closed_vertices, hull

SIGMA = W
DELTA = (1-CLOW)/2
STAGES = ("1", "2", "3", "10", "infty")
PROBE = np.array([0., 1.97])


def vertices(stage):
    if stage == "infty":
        x = B*SIGMA/(1-A)
        off = DELTA*x
        v = [(-x, -SIGMA), (A*x-B*(SIGMA+off), -SIGMA-off), (x, -SIGMA-off)]
        points = hull(v+[(-px,-qx) for px,qx in v])
    else:
        points = closed_vertices(int(stage), DELTA)
    return [(p, q-p) for p,q in points]


def write_csv(path, names, rows):
    with path.open("w", newline="") as f:
        w=csv.writer(f)
        w.writerow(names)
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out=parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    vertex_rows = []
    for k in STAGES:
        for i,(th,om) in enumerate(vertices(k)):
            vertex_rows.append((k,i,str(th),str(om),float(th),float(om)))
    write_csv(out/"geometry_vertices.csv",
              ["age","vertex","theta_rational","omega_rational","theta","omega"],vertex_rows)
    pts=np.array(vertices("10"),dtype=float)
    transformed=pts*np.array([2.,.5])
    vnorm=(transformed**2).sum(axis=1)
    normals=np.array([[4.,1.],[4.,-1.],[-4.,1.],[-4.,-1.]])
    beta=float(np.max(normals@pts.T))
    r_grad=np.sqrt(1.-beta)
    phi_values=np.arange(0,180.125,.25)
    rays=[]
    verified=[]
    for phi in phi_values:
        qdir=np.array([np.cos(np.deg2rad(phi)),np.sin(np.deg2rad(phi))])
        dot=transformed@qdir
        # Solve one scalar quadratic for every translated vertex ellipse.
        roots=-dot+np.sqrt(dot**2+1.-vnorm)
        rad=roots.min()
        at_edge=np.max(((rad*qdir+transformed)**2).sum(axis=1))
        verified.append(abs(at_edge-1.))
        rays.append((phi,rad,r_grad,100*(1-rad),100*(1-r_grad),int(roots.argmin())))
    assert max(verified)<2e-15 and all(row[1]>=row[2]-1e-14 for row in rays)
    write_csv(out/"stage_test_rays.csv",
              ["phi_deg","r_S2","r_S1","radial_erosion_pct_S2","radial_erosion_pct_S1","active_vertex"],
              rays)
    q0=float(np.sum((np.array([2.,.5])*PROBE)**2))
    direct=float(np.max(np.sum(((pts+PROBE)*np.array([2.,.5]))**2,axis=1)))
    ball_component = (R1/"theory"/"hexagon.py").read_bytes()
    summary=dict(source_sha256=hashlib.sha256(ball_component).hexdigest(),
                 cosine_lower=str(CLOW),delta=str(DELTA),position_scale_for_plot=1000,
                 vertices={k:len(vertices(k)) for k in STAGES},barrier_gradient_support=beta,
                 probe={"z":PROBE.tolist(),"nominal_quadratic":q0,"S1_quadratic_plus_gradient":q0+beta,
                        "S2_max_vertex_quadratic":direct,"S1_accepted":q0+beta<=1,
                        "S2_accepted":direct<=1},max_radial_boundary_residual=max(verified))
    assert not summary["probe"]["S1_accepted"] and summary["probe"]["S2_accepted"]
    (out/"geometry.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
