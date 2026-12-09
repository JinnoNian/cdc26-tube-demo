"""Monte Carlo horizon sweep for the three PSF variants (see spec.md)."""

import json
import pathlib
import sys
import time

import numpy as np

import psf

HORIZONS = [3, 4, 5, 6, 8, 10, 12, 14, 16, 20]
N_ROLL = 50
T = 150
SEED0 = 1000
# horizon at which each variant is run in the fallback stress test
STRESS_N = dict(proposed=10, B1=6, B2=3)
DROPOUTS = [0.0, 0.3, 0.7, 1.0]


def aggregate(recs):
    used = [r for r in recs if r["no_init"] == 0]
    steps = sum(r["steps"] for r in used)
    out = dict(
        n_roll=len(recs),
        n_no_init=sum(r["no_init"] for r in recs),
        n_used=len(used),
        steps=steps,
        fresh=sum(r["fresh"] for r in used),
        fresh_fail=sum(r["fresh_fail"] for r in used),
        tail=sum(r["tail"] for r in used),
        terminal=sum(r["terminal"] for r in used),
        loss=sum(r["loss"] for r in used),
        viol=sum(r["viol"] for r in used),
        dom_viol=sum(r["dom_viol"] for r in used),
        input_viol=sum(r["input_viol"] for r in used),
        first_loss=[r["first_loss"] for r in used if r["loss"]],
    )
    wsteps = sum(r["width_steps"] for r in used)
    out["skip"] = sum(r["skip"] for r in used)
    out["fresh_fail_rate"] = out["fresh_fail"] / steps if steps else float("nan")
    out["width_mean"] = (sum(r["width_sum"] for r in used) / wsteps) if wsteps else float("nan")
    out["comp_mean"] = (sum(r["comp_sum"] for r in used) / wsteps) if wsteps else float("nan")
    out["interv_mean"] = (sum(r["interv_sum"] for r in used) / steps) if steps else float("nan")
    out["survival"] = 1.0 - out["loss"] / len(used) if used else float("nan")
    return out


def main():
    results = {}
    t0 = time.time()
    for name in psf.METHODS:
        results[name] = {}
        for N in HORIZONS:
            recs = [psf.rollout(name, N, SEED0 + k, T=T) for k in range(N_ROLL)]
            agg = aggregate(recs)
            agg["terminal_radius"] = psf.terminal_radius(name, N)
            agg["eps_N"] = float(psf.margins(name, N)[N])
            agg["Lh_epsN"] = float(psf.method_data(name)["Lh"] * psf.margins(name, N)[N])
            results[name][N] = agg
            print(f"{name:9s} N={N:3d} | no-init {agg['n_no_init']:2d}/{agg['n_roll']}"
                  f" | fresh-fail {agg['fresh_fail_rate']:.3f}"
                  f" | width {agg['width_mean']:.3f}"
                  f" | interv {agg['interv_mean']:.3f}"
                  f" | viol {agg['viol']}/{agg['steps']}"
                  f" | loss {agg['loss']} | eps_N {agg['eps_N']:.4f}"
                  f" | r_term {agg['terminal_radius']:.4f}", flush=True)
        print()

    stress = {}
    print("fallback stress test (solver dropout)")
    for name in psf.METHODS:
        N = STRESS_N[name]
        stress[name] = {}
        for p in DROPOUTS:
            recs = [psf.rollout(name, N, SEED0 + k, T=T, dropout=p)
                    for k in range(N_ROLL)]
            agg = aggregate(recs)
            agg["N"] = N
            stress[name][p] = agg
            print(f"{name:9s} N={N:3d} p={p:.1f} | skip {agg['skip']:5d}"
                  f" | fresh {agg['fresh']:5d} | fresh-fail {agg['fresh_fail']:4d}"
                  f" | tail {agg['tail']:5d} | terminal {agg['terminal']:5d}"
                  f" | loss {agg['loss']} | viol {agg['viol']}/{agg['steps']}"
                  f" | dom-viol {agg['dom_viol']} | in-viol {agg['input_viol']}",
                  flush=True)
        print()
    print(f"elapsed {time.time() - t0:.1f}s")

    meta = dict(horizons=HORIZONS, n_roll=N_ROLL, T=T, seed0=SEED0,
                stress_N=STRESS_N, dropouts=DROPOUTS,
                du=psf.DU, q_lo=0.2, q_hi=0.6,
                constants={k: v for k, v in psf._C.items() if k != "vertex_check"})
    out = pathlib.Path(__file__).with_name("results.json")
    out.write_text(json.dumps(dict(meta=meta, results=results, stress=stress), indent=2))
    print(f"written {out}")


if __name__ == "__main__":
    sys.exit(main())
