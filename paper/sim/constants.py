"""Offline constants for the contraction-tightened PSF example.

Computes the metric M and rate rho certifying eq:JK_contraction for the fixed
ancillary gain K_f, all per-metric constants of the three certification variants,
and the two terminal sets. See spec.md for the frozen specification.
"""

import json
import pathlib

import cvxpy as cp
import numpy as np

DT = 0.1
G = 5.0
WBAR = 0.01
UMAX = 10.0
THETA_MAX = 0.5
OMEGA_MAX = 2.0
KF = np.array([[-15.0, -11.0]])

# D = [-theta_max, theta_max] x [-omega_max, omega_max]
HX = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
HXB = np.array([THETA_MAX, THETA_MAX, OMEGA_MAX, OMEGA_MAX])
# U = [-umax, umax]
HU = np.array([[1.0], [-1.0]])
HUB = np.array([UMAX, UMAX])

C_MIN = float(np.cos(THETA_MAX))
C_MAX = 1.0
B = np.array([[0.0], [DT]])


def A_of_c(c):
    return np.array([[1.0, DT], [DT * G * c, 1.0]])


def JK_of_c(c):
    return A_of_c(c) + B @ KF


VERTICES = [JK_of_c(C_MIN), JK_of_c(C_MAX)]


def induced_norm(J, M):
    """||M^{1/2} J M^{-1/2}||_2."""
    Ms = np.linalg.cholesky(M)  # M = Ms Ms^T
    # M^{1/2} via symmetric square root for a faithful induced norm
    evals, evecs = np.linalg.eigh(M)
    root = evecs @ np.diag(np.sqrt(evals)) @ evecs.T
    iroot = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    del Ms
    return float(np.linalg.norm(root @ J @ iroot, 2))


def solve_metric(rho, objective="feasibility", eps_pd=1e-6):
    """LMI in M for fixed K and fixed rho (Schur complement form)."""
    M = cp.Variable((2, 2), symmetric=True)
    cons = [M >> eps_pd * np.eye(2)]
    for J in VERTICES:
        blk = cp.bmat([[rho**2 * M, J.T @ M], [M @ J, M]])
        cons.append(blk >> 0)
    if objective == "min_m22":
        cons.append(cp.trace(M) == 1.0)
        prob = cp.Problem(cp.Minimize(M[1, 1]), cons)
    elif objective == "max_lmin":
        beta = cp.Variable()
        cons += [M << np.eye(2), M >> beta * np.eye(2)]
        prob = cp.Problem(cp.Maximize(beta), cons)
    else:
        cons.append(cp.trace(M) == 1.0)
        prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if M.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    Mv = 0.5 * (M.value + M.value.T)
    Mv = Mv / np.trace(Mv)
    if np.min(np.linalg.eigvalsh(Mv)) <= 0:
        return None
    return Mv


def certified_rho(M, tol=1e-9):
    """Smallest rho certified by the two vertices (exact, by convexity)."""
    return max(induced_norm(J, M) for J in VERTICES) + tol


def bisect_rho(objective="feasibility", lo=0.5, hi=0.999, iters=40):
    best = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        M = solve_metric(mid, objective)
        if M is not None and certified_rho(M) <= mid + 1e-7:
            best = (mid, M)
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-6:
            break
    return best


def physical_quantities(M, rho):
    evals = np.linalg.eigvalsh(M)
    iroot = np.linalg.inv(np.linalg.cholesky(M)).T  # not used for norms below
    del iroot
    Minv = np.linalg.inv(M)

    def sup_M(a):  # ||M^{-1/2} a||_2 for a column vector a
        a = np.asarray(a).reshape(-1, 1)
        return float(np.sqrt(a.T @ Minv @ a))

    wbar_M = WBAR * np.sqrt(M[1, 1])
    eps_inf = wbar_M / (1.0 - rho)

    d = np.array([sup_M(HX[j]) for j in range(HX.shape[0])])
    g = np.array([sup_M(KF.T @ HU[j]) for j in range(HU.shape[0])])
    d2 = np.linalg.norm(HX, axis=1)
    g2 = np.array([float(np.linalg.norm(KF.T @ HU[j])) for j in range(HU.shape[0])])

    # grad h(x) = (-2 theta/theta_max^2, -2 omega/omega_max^2); max of the PSD
    # quadratic form ||M^{-1/2} grad h||^2 over the box is attained at a vertex.
    Gmat = np.diag([-2.0 / THETA_MAX**2, -2.0 / OMEGA_MAX**2])
    verts = np.array([[s1 * THETA_MAX, s2 * OMEGA_MAX] for s1 in (-1, 1) for s2 in (-1, 1)])
    grads = verts @ Gmat.T
    Lh_M = max(sup_M(gr) for gr in grads)
    Lh_2 = float(np.max(np.linalg.norm(grads, axis=1)))

    L_F = max(induced_norm(A_of_c(c), M) for c in (C_MIN, C_MAX))
    L_K2 = max(float(np.linalg.norm(JK_of_c(c), 2)) for c in (C_MIN, C_MAX))

    r_D = float(np.min(HXB / d))
    r_U = float(np.min(HUB / g))
    r_h = 1.0 / Lh_M
    r_max = min(r_D, r_U, r_h)

    return dict(
        M=M.tolist(),
        rho=rho,
        cond_M=float(evals[-1] / evals[0]),
        lam_max_M=float(evals[-1]),
        lam_min_M=float(evals[0]),
        wbar_M=float(wbar_M),
        wbar_2=WBAR,
        eps_inf=float(eps_inf),
        d=d.tolist(),
        g=g.tolist(),
        d2=d2.tolist(),
        g2=g2.tolist(),
        Lh_M=float(Lh_M),
        Lh_2=float(Lh_2),
        L_F=float(L_F),
        L_K2=float(L_K2),
        r_D=r_D,
        r_U=r_U,
        r_h=r_h,
        r_max=float(r_max),
        terminal_margin=float(r_max - eps_inf),
        gate_ok=bool(eps_inf < r_max),
        Lh_eps=float(Lh_M * eps_inf),
    )


def vertex_margins(M, rho):
    """PSD margin lambda_min(rho^2 M - J^T M J) at the vertices and on a grid."""
    out = {}
    for tag, c in (("c_min", C_MIN), ("c_max", C_MAX)):
        J = JK_of_c(c)
        out[tag] = dict(
            induced=induced_norm(J, M),
            psd_margin=float(np.min(np.linalg.eigvalsh(rho**2 * M - J.T @ M @ J))),
        )
    cs = np.linspace(C_MIN, C_MAX, 2001)
    out["grid"] = dict(
        max_induced=max(induced_norm(JK_of_c(c), M) for c in cs),
        min_psd_margin=min(
            float(np.min(np.linalg.eigvalsh(rho**2 * M - JK_of_c(c).T @ M @ JK_of_c(c))))
            for c in cs
        ),
    )
    return out


def main():
    base = bisect_rho("feasibility")
    if base is None:
        raise SystemExit("no common metric found")
    rho_star = certified_rho(base[1])
    print(f"rho* (bisection, feasibility) = {rho_star:.6f}")

    # rho* is the infimum over metrics for this K and is attained only on the
    # boundary, so the reported rate is a slightly larger round value for which
    # the vertex LMIs hold with a strictly positive margin.
    candidates = []
    for rho_t in (0.902, 0.905, 0.91, 0.92, 0.95):
        for obj in ("feasibility", "min_m22", "max_lmin"):
            M = solve_metric(float(rho_t), obj)
            if M is None:
                continue
            if certified_rho(M) > rho_t:
                continue
            q = physical_quantities(M, float(rho_t))
            q["objective"] = obj
            q["rho_certified"] = certified_rho(M)
            candidates.append(q)
            print(f"  cand rho={rho_t:.3f} {obj:12s} eps_inf={q['eps_inf']:.4f}"
                  f" r_max={q['r_max']:.4f} margin={q['terminal_margin']:.4f}"
                  f" cond={q['cond_M']:.2f} Lh_M={q['Lh_M']:.3f}"
                  f" L_F={q['L_F']:.4f} gate={q['gate_ok']}")

    feasible = [c for c in candidates if c["gate_ok"]]
    print(f"candidates: {len(candidates)}, passing gate eps_inf < r_max: {len(feasible)}")
    if not feasible:
        for c in sorted(candidates, key=lambda z: -z["terminal_margin"])[:5]:
            print("  rejected:", c["objective"], f"rho={c['rho']:.4f}",
                  f"eps_inf={c['eps_inf']:.4f}", f"r_max={c['r_max']:.4f}")
        raise SystemExit("existence gate eps_inf < r_max failed for all candidates")

    best = max(feasible, key=lambda z: z["terminal_margin"])
    M = np.array(best["M"])
    best["vertex_check"] = vertex_margins(M, best["rho"])
    best["r"] = best["r_max"]
    best["r_ZfP"] = best["r_max"] - best["eps_inf"]

    print("\nselected candidate")
    for k in ("objective", "rho", "cond_M", "wbar_M", "eps_inf", "Lh_M", "Lh_2",
              "L_F", "L_K2", "r_D", "r_U", "r_h", "r_max", "terminal_margin", "Lh_eps"):
        print(f"  {k:16s} = {best[k]}")
    print("  M =", np.array2string(M, precision=6))
    print("  vertex check:", json.dumps(best["vertex_check"], indent=2))

    out = pathlib.Path(__file__).with_name("constants.json")
    out.write_text(json.dumps(best, indent=2))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
