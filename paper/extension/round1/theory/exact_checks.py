"""Exact rational witnesses for the original pendulum and two proof boundaries.

Run with Python 3. No third-party packages. Decimal source coefficients are
read as rational numbers. JSON includes floating renderings only for display.
"""
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[2] / "sim" / "constants.json"


def display(x):
    return {"exact": str(x), "decimal": float(x)}


def det(m):
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def bilinear(x, m, y):
    return sum(x[i] * m[i][j] * y[j] for i in range(2) for j in range(2))


def edge_checks(m_target, m_source, gain, cosine):
    cols = ((F(1), cosine / 2 - F(3, 2)), (F(1, 10), F(-1, 10)))
    res = [[gain**2 * m_source[i][j] - bilinear(cols[i], m_target, cols[j])
            for j in range(2)] for i in range(2)]
    assert res[0][1] == res[1][0]
    assert res[0][0] > 0 and det(res) > 0
    return {"leading_minor": display(res[0][0]), "determinant": display(det(res))}


def rational_input(path):
    data = json.loads(path.read_text(), parse_float=Decimal)
    return data


def check_anchor(original):
    data = rational_input(original)
    m = [[F(t) for t in row] for row in data["M"]]
    assert m[0][1] == m[1][0] and m[0][0] > 0 and det(m) > 0
    rho_paper = F(data["rho"])
    rho_strict = F("0.901")
    # cos(y) >= 1-y^2/2 on |y| <= 1/2. This intentionally enlarges the segment.
    endpoint_rows = {str(rho): {str(c): edge_checks(m, m, rho, c)
                                for c in (F(7, 8), F(1))}
                     for rho in (rho_paper, rho_strict)}

    # Upper rational values used only in the independent certificate.
    w_upper = F("0.004725")
    cap_strict = w_upper / (1 - rho_strict)
    assert F(1,100)**2 * m[1][1] < w_upper**2
    r = F(data["r"])
    r_z = F(data["r_ZfP"])
    paper_cap_upper = F("0.04822")
    assert w_upper / (1-rho_paper) <= paper_cap_upper
    assert rho_strict*r + w_upper < r
    # Every first step from a valid paper-capped start has this tighter bound.
    after_one = rho_strict * paper_cap_upper + w_upper
    assert after_one <= paper_cap_upper and r_z + after_one < r

    inv = [[m[1][1]/det(m), -m[0][1]/det(m)],
           [-m[1][0]/det(m), m[0][0]/det(m)]]
    axes = [[1, 0], [0, 1]]
    dual2 = [bilinear(ax, inv, ax) for ax in axes]
    k_dual2 = bilinear([-15, -11], inv, [-15, -11])
    # Bounds on actual state in X_R and its direct terminal control.
    assert r**2*dual2[0] < F(1,4) and r**2*dual2[1] < 4
    assert r**2*k_dual2 < 100
    h_loss_coeff = 4*dual2[0] + F(1,4)*dual2[1]
    assert r**2*h_loss_coeff < 1
    # The terminal nominal ball lies in every anchor-tightened stage set.
    # Tightening for h uses max ||M^{-1/2} grad(h)|| over the whole box.
    lh2 = max(bilinear([s, t], inv, [s, t]) for s in (-4, 4) for t in (-1, 1))
    h_terminal_lower = 1-r_z**2*h_loss_coeff
    h_test_slack = h_terminal_lower**2 - paper_cap_upper**2*lh2
    assert h_terminal_lower > 0 and h_test_slack > 0
    for d, limit in zip(dual2, (F(1,2), F(2))):
        assert (r_z + paper_cap_upper)**2*d < limit**2
    assert (r_z + paper_cap_upper)**2*k_dual2 < 100

    return {"constants_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "M_decimal_treated_as_rational": [[str(x) for x in row] for row in m],
            "cosine_interval": ["7/8","1"], "strict_vertex_checks": endpoint_rows,
            "wbar_upper": display(w_upper), "independent_strict_rho": display(rho_strict),
            "paper_cap_upper": display(paper_cap_upper),
            "one_step_from_upper_cap": display(after_one),
            "strict_rho_invariant_error_cap": display(cap_strict),
            "true_terminal_invariance_slack": display(r-(rho_strict*r+w_upper)),
            "true_terminal_inclusion_slack_after_step": display(r-r_z-after_one),
            "terminal_nominal_barrier_lower": display(h_terminal_lower),
            "terminal_tightened_barrier_test_squared_slack": display(h_test_slack)}


def reset_counterexample():
    # x+ = x/2 + u + w, K=0, u in [-.1,.1], |w|<=1, X=D=[-3,3].
    # Xf=[-.25,.25] is nominally invariant at u=0 and respects cap=2.
    zf, ulim, rho, noise, bound = F(1,4), F(1,10), F(1,2), F(1), F(3)
    cap = noise / (1-rho)
    assert zf + cap < bound and rho*zf <= zf and rho*cap+noise == cap
    first_x = noise
    lower_next_nom = rho*first_x-ulim
    shifted_center, initial_nonzero_radius = F(0), noise
    shifted_next_error = rho*initial_nonzero_radius + noise
    assert lower_next_nom > zf
    assert abs(first_x-shifted_center) == initial_nonzero_radius
    assert shifted_next_error <= cap and shifted_next_error < bound
    return {"N": 1, "fresh_after_disturbance_min_nominal_terminal": str(lower_next_nom),
            "terminal_radius": str(zf), "shifted_initial_radius": str(initial_nonzero_radius),
            "shifted_next_radius": str(shifted_next_error)}


def single_source_limit():
    # Source ellipses diagonals (1,.25), (.25,1), both at radius 1.
    # Add redundant I at radius 3. One-step A = [[1,1],[0,0]], target I.
    # Bound attained by intersection in direction (1,1) at x1=x2=2/sqrt(5).
    eta = F(1,4)
    single2 = 1 + 1/eta
    exact2 = 4/(1+eta)
    witness_sq_coordinate = 1/(1+eta)
    dual_weight = F(2)/(1+eta)
    assert (1+eta)*witness_sq_coordinate == 1
    assert 2*witness_sq_coordinate < 9
    assert dual_weight*(1+eta) == 2
    assert 2*dual_weight == exact2 and exact2 < single2
    return {"pairwise_bound_squared": str(single2),
            "exact_intersection_bound_squared": str(exact2),
            "two_weights": [str(dual_weight),str(dual_weight)],
            "change_in_radius_percent": (1-math.sqrt(exact2/single2))*100}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constants", type=Path, default=ORIGINAL)
    args = parser.parse_args()
    report = {"original_pendulum": check_anchor(args.constants),
              "reset_counterexample": reset_counterexample(),
              "one_source_limitation": single_source_limit()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
