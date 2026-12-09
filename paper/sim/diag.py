"""Diagnostics: how many nominal steps are needed to reach Z_f^P under
saturated backup feedbacks, and from which initial states."""

import json
import pathlib

import numpy as np

from constants import DT, G, KF, UMAX, THETA_MAX, OMEGA_MAX

C = json.loads(pathlib.Path(__file__).with_name("constants.json").read_text())
M = np.array(C["M"])
rho = C["rho"]
eps_inf = C["eps_inf"]
r = C["r_max"]
r_ZfP = r - eps_inf


def nrm_M(x):
    x = np.atleast_2d(x)
    return np.sqrt(np.einsum("ij,jk,ik->i", x, M, x))


def step(x, u):
    th, om = x[:, 0], x[:, 1]
    return np.stack([th + DT * om, om + DT * (G * np.sin(th) + u)], axis=1)


def steps_to_terminal(x0, K, nmax=60):
    x = np.atleast_2d(x0).astype(float)
    alive = np.ones(len(x), dtype=bool)
    out = np.full(len(x), -1)
    for k in range(nmax):
        inside = (nrm_M(x) <= r_ZfP) & alive
        out[inside & (out < 0)] = k
        u = np.clip((x @ K.T).ravel(), -UMAX, UMAX)
        x = step(x, u)
        inD = (np.abs(x[:, 0]) <= THETA_MAX) & (np.abs(x[:, 1]) <= OMEGA_MAX)
        alive &= inD
    return out


def main():
    print(f"r = {r:.4f}, eps_inf = {eps_inf:.4f}, r_ZfP = {r_ZfP:.4f}")
    print("Z_f^P extent: |theta| <=", round(r_ZfP * np.sqrt(np.linalg.inv(M)[0, 0]), 4),
          " |omega| <=", round(r_ZfP * np.sqrt(np.linalg.inv(M)[1, 1]), 4))

    gains = {
        "K_f=[-15,-11]": KF,
        "2*K_f": 2 * KF,
        "[-30,-14]": np.array([[-30.0, -14.0]]),
        "[-60,-18]": np.array([[-60.0, -18.0]]),
        "deadbeat [-105,-20]": np.array([[-105.0, -20.0]]),
    }

    qs = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    phis = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    Q, P = np.meshgrid(qs, phis, indexing="ij")
    X0 = np.stack([(Q * THETA_MAX * np.cos(P)).ravel(),
                   (Q * OMEGA_MAX * np.sin(P)).ravel()], axis=1)

    for name, K in gains.items():
        k = steps_to_terminal(X0, K)
        print(f"\n{name}: reached {np.mean(k >= 0) * 100:.0f}% of grid")
        for qi, q in enumerate(qs):
            kk = k[qi * len(phis):(qi + 1) * len(phis)]
            ok = kk[kk >= 0]
            print(f"   q={q:.1f}: reach {len(ok):2d}/{len(phis)}"
                  f"  median steps {np.median(ok) if len(ok) else float('nan'):.0f}"
                  f"  max {ok.max() if len(ok) else -1}")


if __name__ == "__main__":
    main()
