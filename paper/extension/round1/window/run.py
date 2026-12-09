"""Physical-disturbance scan for the finite-memory support comparator."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT / "sim"))
import availability
import psf

HORIZONS = [2, 4, 6, 10, 15, 20]
AMPLITUDES = [0.0, 0.0025, 0.005, 0.01]
DEPTHS = [0, 1, 2, 4]
NORMALS = np.array([[1., 0.], [0., 1.], psf.KF,
                    [4., 1.], [4., -1.], [-4., 1.], [-4., -1.]])
C_ENDPOINTS = [np.cos(psf.THETA_MAX), 1.]
JAC = [np.array([[1., psf.DT], [psf.DT*psf.G*c, 1.]])
       + np.outer([0., psf.DT], psf.KF) for c in C_ENDPOINTS]


def suffix_table(depth, amplitude):
    """Return stage offsets in angle, rate, ancillary input and safety function."""
    nmax = max(HORIZONS)
    anchor = psf.margins("proposed", nmax) * (amplitude / psf.WBAR)
    rows = NORMALS[None, :, :]
    sums = np.zeros((1, len(NORMALS)))
    suffixes = []
    for k in range(depth + 1):
        old = np.sqrt(np.einsum("bni,ij,bnj->bn", rows, psf.MINV, rows))
        suffixes.append((sums, old))
        if k < depth:
            sums = np.concatenate([sums + amplitude * abs(rows[:, :, 1])] * 2)
            rows = np.concatenate([rows @ vertex for vertex in JAC])
    table = []
    for n in range(nmax + 1):
        k = min(n, depth)
        offsets, factors = suffixes[k]
        h = np.max(offsets + anchor[n-k] * factors, axis=0)
        table.append([h[0], h[1], h[2], h[3:].max()])
    return np.array(table)


def common_masks(x, tables, clip):
    """All methods see exactly the same candidate trajectories."""
    tm = np.stack(tables)
    nmax = max(HORIZONS)
    angle = np.full_like(psf.U_GRID, x[0])
    rate = np.full_like(psf.U_GRID, x[1])
    u = psf.U_GRID.copy()
    active = np.ones((len(tables), len(u)), dtype=bool)
    record = []
    for j in range(nmax):
        k = j+1
        active &= abs(u) <= psf.UMAX - tm[:, j, 2, None] + psf.FTOL
        angle, rate = (angle + psf.DT*rate,
                       rate + psf.DT*(psf.G*np.sin(angle)+u))
        energy = psf.M[0,0]*angle**2 + 2*psf.M[0,1]*angle*rate + psf.M[1,1]*rate**2
        inside = energy <= psf.R_ZFP**2
        barrier = 1-(angle/psf.THETA_MAX)**2 - (rate/psf.OMEGA_MAX)**2
        active &= abs(angle) <= psf.THETA_MAX - tm[:, k, 0, None] + psf.FTOL
        active &= abs(rate) <= psf.OMEGA_MAX - tm[:, k, 1, None] + psf.FTOL
        active &= barrier >= tm[:, k, 3, None] - psf.FTOL
        if k in HORIZONS:
            record.append(active & (energy <= (psf.R_ZFP + psf.FTOL)**2))
        raw = np.where(inside, psf.KF[0]*angle + psf.KF[1]*rate,
                       psf.KPLAN[0]*angle + psf.KPLAN[1]*rate)
        u = np.clip(raw, -clip[k], clip[k])
    return np.stack(record, axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    states = availability.sample_states()[:256]
    clip = psf.UMAX - psf.G_M * psf.margins("proposed", max(HORIZONS))
    assembly = time.perf_counter()
    tables = [suffix_table(d, w) for w in AMPLITUDES for d in DEPTHS]
    time_tables = time.perf_counter() - assembly
    tables_arr = np.array(tables).reshape(len(AMPLITUDES), len(DEPTHS), -1, 4)
    assert np.max(np.diff(tables_arr, axis=1)) < 1e-12
    reference_table = psf.margins("proposed", max(HORIZONS))[:, None] * np.r_[psf.D_M, psf.G_M, psf.LH_M]
    np.testing.assert_allclose(tables_arr[-1, 0], reference_table, atol=1e-14)
    batch_start = time.perf_counter()
    bits = np.stack([np.packbits(common_masks(x, tables, clip), axis=-1, bitorder="little")
                     for x in states])
    eval_seconds = time.perf_counter() - batch_start
    bits = bits.reshape(len(states), len(AMPLITUDES), len(DEPTHS), len(HORIZONS), -1)
    masks = np.unpackbits(bits, axis=-1, count=len(psf.U_GRID), bitorder="little").astype(bool)
    assert not np.any(masks[:, :, :-1] & ~masks[:, :, 1:])
    assert (masks[:, 0] == masks[:, 0, :1]).all()
    for i in range(0, len(states), 16):
        for j, horizon in enumerate(HORIZONS):
            mask, _, _ = psf.certify(states[i], "proposed", horizon)
            np.testing.assert_array_equal(masks[i, -1, 0, j], mask)
    counts = masks.sum(axis=-1)
    with (out / "sensitivity.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["wmax","depth","horizon","states","states_with_certificate",
                         "width_mean","gained_actions_vs_depth_0","states_with_action_gain"])
        for a, w in enumerate(AMPLITUDES):
            for d, depth in enumerate(DEPTHS):
                for j, n in enumerate(HORIZONS):
                    c = counts[:, a, d, j]
                    gain = c-counts[:, a, 0, j]
                    writer.writerow([w,depth,n,len(states),int((c>0).sum()),
                                     float(c.mean()*psf.WIDTH_SCALE),int(gain.sum()),
                                     int((gain>0).sum())])
    np.savez_compressed(out / "sensitivity_raw.npz", states=states, actions=psf.U_GRID,
                        amplitudes=AMPLITUDES, depths=DEPTHS, horizons=HORIZONS,
                        offsets=tables_arr, certified_packed=bits)
    meta = {"python":platform.python_version(), "numpy":np.__version__,
            "seed":7, "original_sample_size":2000, "indices":"[0,256)",
            "offline_all_tables_s":time_tables,"all_mask_eval_s":eval_seconds,
            "online_timing_scope":"one vectorized joint traversal for all 16 settings",
            "independent_archived_mask_comparisons":16*len(HORIZONS),
            "self_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "sim_sha256":{name:hashlib.sha256((PROJECT/"sim"/name).read_bytes()).hexdigest()
                          for name in ("psf.py","availability.py","constants.json")}}
    (out / "run.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
