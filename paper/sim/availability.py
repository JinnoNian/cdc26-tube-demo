"""Certificate availability over a fixed state sample.

The closed-loop study in run_mc.py self-selects benign states (the filter keeps
the state where certificates exist), so it cannot expose the horizon dependence
on its own. Here the same certification problem is solved at a fixed sample of
states, identical for all methods and horizons, which isolates the effect of the
deviation recursion on the certifiable input set.
"""

import json
import pathlib

import numpy as np

import psf

N_SAMPLES = 2000
SEED = 7
Q_LO, Q_HI = 0.10, 0.95
HORIZONS = list(range(2, 21))


def sample_states(n=N_SAMPLES, seed=SEED):
    rng = np.random.default_rng(seed)
    q = rng.uniform(Q_LO, Q_HI, size=n)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return np.stack([q * psf.THETA_MAX * np.cos(phi),
                     q * psf.OMEGA_MAX * np.sin(phi)], axis=1)


def horizon_limits():
    """Closed-form largest horizon with a nonempty terminal set / feasible
    barrier restriction, per method."""
    lim = {}
    for name in psf.METHODS:
        m = psf.method_data(name)
        n_term, n_bar = None, None
        for N in range(1, 200):
            eN = psf.margins(name, N)[N]
            if n_term is None and psf.terminal_radius(name, N) <= 0.0:
                n_term = N - 1
            if n_bar is None and m["Lh"] * eN > 1.0:
                n_bar = N - 1
            if n_term is not None and n_bar is not None:
                break
        lim[name] = dict(N_terminal_max=n_term, N_barrier_max=n_bar)
    return lim


def main():
    X = sample_states()
    out = {}
    for name in psf.METHODS:
        out[name] = {}
        for N in HORIZONS:
            avail = np.zeros(len(X), dtype=bool)
            width = np.zeros(len(X))
            comps = np.zeros(len(X), dtype=int)
            for k, x in enumerate(X):
                feas, _, _ = psf.certify(x, name, N)
                avail[k] = feas.any()
                width[k] = feas.sum() * psf.WIDTH_SCALE
                comps[k] = psf.n_components(feas)
            out[name][N] = dict(
                availability=float(avail.mean()),
                width_mean=float(width.mean()),
                width_mean_avail=float(width[avail].mean()) if avail.any() else 0.0,
                comp_max=int(comps.max()),
                comp_mean_avail=float(comps[avail].mean()) if avail.any() else 0.0,
                eps_N=float(psf.margins(name, N)[N]),
                r_term=float(psf.terminal_radius(name, N)),
            )
            print(f"{name:9s} N={N:3d} avail {out[name][N]['availability']:.3f}"
                  f"  width {out[name][N]['width_mean']:6.3f}"
                  f"  comp_max {out[name][N]['comp_max']}", flush=True)
        print()

    lim = horizon_limits()
    print("closed-form horizon limits:", json.dumps(lim))
    payload = dict(meta=dict(n_samples=N_SAMPLES, seed=SEED, q_lo=Q_LO, q_hi=Q_HI,
                             horizons=HORIZONS, limits=lim),
                   results=out)
    p = pathlib.Path(__file__).with_name("availability.json")
    p.write_text(json.dumps(payload, indent=2))
    print("written", p)


if __name__ == "__main__":
    main()
