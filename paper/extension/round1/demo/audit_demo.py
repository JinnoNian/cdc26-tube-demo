"""Reproduce the existing CDC2026 flight demo without writing to its checkout."""
import argparse
import csv
import hashlib
import importlib
import os
import json
import platform
import shutil
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
REPO = Path(os.environ.get("CDC2026_DEMO_SOURCE", PROJECT / "cdc26-tube-demo")).resolve()
SOURCE_REVISION = "cf6cf45627721904d146b5c0586111780f132d3f"
sys.path.insert(0, str(REPO / "scripts"))
import train_flight_policy as actor
import flight_experiment as flight
import rigidbody_validation as rigid


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(out):
    original = actor.evaluate
    validation, candidates = [], []
    def logged(policies, episodes):
        scores, rms = original(policies, episodes)
        if len(policies) == 1:
            validation.append({"iteration": len(validation), "return": scores[0], "RMSE_m": rms[0],
                               **{f"weight_{j}": w for j, w in enumerate(policies.ravel())}})
        elif len(policies) == 2 * actor.DIRECTIONS:
            iteration = len(validation)
            for j, (score, error) in enumerate(zip(scores, rms)):
                candidates.append({"iteration": iteration, "direction": j % actor.DIRECTIONS,
                                   "sign": 1 if j < actor.DIRECTIONS else -1,
                                   "mean_return": score, "RMSE_m": error})
        return scores, rms
    start = time.perf_counter()
    actor.evaluate = logged
    try:
        weights, best = actor.train()
    finally:
        actor.evaluate = original
    cp = actor.checkpoint(weights, best)
    write_json(out / "waypoint_policy_retrained.json", cp)
    write_rows(out / "training_validation.csv", validation)
    write_rows(out / "training_candidates.csv", candidates)
    held = actor.make_episodes(np.random.default_rng(actor.TEST_SEED), cp["held_out"]["episodes"])
    exported_weights = np.array(cp["weights"])
    policies = np.stack([np.zeros_like(exported_weights), exported_weights])
    trials = []
    for index in range(cp["held_out"]["episodes"]):
        episodes = tuple(a[index:index+1] if i < 2 else a[:, index:index+1] for i, a in enumerate(held))
        scores, rms = original(policies, episodes)
        trials.append({"episode": index, "seed": actor.TEST_SEED, "zero_return": scores[0],
                       "trained_return": scores[1], "zero_RMSE_m": rms[0], "trained_RMSE_m": rms[1]})
    write_rows(out / "heldout_policy.csv", trials)
    source = json.loads(actor.POLICY_PATH.read_text())
    results = {"git_revision": SOURCE_REVISION, "source_sha256": sha(actor.POLICY_PATH),
               "retrained_sha256": sha(out / "waypoint_policy_retrained.json"),
               "checkpoint_equal": cp == source,
               "maximum_exported_weight_difference": float(np.abs(np.array(source["weights"]) - exported_weights).max()),
               "best_validation_iteration": best, "elapsed_seconds": time.perf_counter() - start,
               "held_out": cp["held_out"], "validation_records": len(validation),
               "perturbation_records": len(candidates)}
    write_json(out / "policy_check.json", results)
    print(json.dumps(results), flush=True)
    if not results["checkpoint_equal"]:
        raise ValueError("Retrained checkpoint differs. Compare records before claiming reproduction.")


def read_frozen(filename):
    return json.loads((REPO / "docs" / "data" / filename).read_text().split("=", 1)[1].strip().rstrip(";"))


def run_eval(out, config):
    outer = config == "outer"
    reserves = (0.0, 0.0, 0.0)
    if config == "rigid_guarded":
        tau = rigid.ATTITUDE_KD / rigid.ATTITUDE_KP + rigid.MOTOR_TIME
        reserves = (flight.SPEED * tau + 0.5 * flight.INPUT * tau**2, flight.INPUT*tau, flight.WIND)
    archived = read_frozen("flights.js" if outer else "rigidbody.js")
    count, first_seed = (flight.EPISODES, flight.FIRST_SEED) if outer else (8, rigid.HELD_OUT_SEED)
    rows, comparisons = [], []
    for n in (9, 12):
        frozen = archived if n == 9 else archived["longHorizon"]
        if config == "rigid_unguarded":
            frozen = archived["matchedUnguarded" if n == 9 else "matchedUnguardedLong"]
        for method in flight.METHODS:
            runs, physics, raw = [], [], {}
            for seed in range(first_seed, first_seed + count):
                sim = None if outer else rigid.Quadrotor()
                data = flight.run_flight(method, n, seed, plant_step=sim, with_plans=False, reserves=reserves,
                                         initial_offset=None if outer else rigid.GUARDED_INITIAL_OFFSET, clip_applied=not outer)
                measured = {key: data[key] for key in ("states", "goals", "requests", "actions", "gusts",
                                                      "status", "planAge", "anchors", "violated", "inputViolated", "seed")}
                if not outer:
                    residuals = rigid.residual_audit(sim, np.kron(flight.A, np.eye(3)),
                                      np.kron(flight.B[:,None], np.eye(3)), np.kron(flight.M, np.eye(3)),
                                      flight.WM, flight.WIND)
                    info = rigid.summarize_physics(sim, residuals)
                    info["commandClipSteps"] = int(np.any(abs(data["unclippedActions"]-data["actions"])>1e-8,axis=1).sum())
                    measured["quaternions_xyzw"] = sim.quaternions
                    measured["unclippedActions"] = data["unclippedActions"]
                    physics.append(info)
                for key, value in measured.items():
                    raw.setdefault(key, []).append(value)
                runs.append(data)
                rows.append({"model": config, "horizon": n, "method": method, "seed":seed,
                             **flight.summarize([data], method!="rl"), **({} if outer else info)})
            np.savez_compressed(out / f"{config}_N{n}_{method}.npz", **raw)
            summary = flight.summarize(runs, method != "rl")
            lhs = dict(summary)
            rhs = dict(frozen["benchmark"]["metrics"][method])
            if not outer:
                lhs.update(rigid.aggregate_physics(physics))
                rhs.update(frozen["physics"][method])
            differences = {k: {"rerun": float(v), "archived": float(rhs[k])} for k, v in lhs.items()
                           if v is not None and abs(v-rhs[k]) > 5.1e-8}
            frozen_flight = frozen["flights"][method]
            replay_deviation = {key: float(np.max(np.abs(np.asarray(runs[0][key])-np.asarray(frozen_flight[key]))))
                                for key in ("states","requests","actions","gusts")}
            comparisons.append({"model":config, "horizon":n, "method":method, "seeds":count,
                                "summaries":lhs, "archived_field_count":len(rhs), "differences_over_5.1e-8":differences,
                                "display_seed_max_absolute_deviation":replay_deviation,
                                "display_seed_statuses_equal":runs[0]["status"] == frozen_flight["status"]})
            print(config,n,method,"fresh",summary["freshCount"],"RMSE",round(summary["rmsTrackingError"],5),flush=True)
    write_rows(out / f"{config}_episodes.csv", rows)
    write_json(out / f"{config}_compare.json", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["train","outer","rigid_guarded","rigid_unguarded","provenance"])
    parser.add_argument("--out", type=Path, default=HERE / "verified")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.part=="train":
        train(args.out)
    elif args.part=="provenance":
        files = ["scripts/train_flight_policy.py","scripts/flight_experiment.py","scripts/rigidbody_validation.py",
                 "model/waypoint_policy.json","docs/data/flights.js","docs/data/rigidbody.js","README.md"]
        hashes = {f:sha(REPO/f) for f in files}
        git = lambda *args: subprocess.check_output(["git","-C",str(REPO),*args],text=True).strip()
        has_git=(REPO/".git").exists() and shutil.which("git") is not None
        write_json(args.out / "provenance.json", {"actual_revision":git("rev-parse","HEAD") if has_git else None,
                   "expected_revision":SOURCE_REVISION,"dirty_status":git("status","--porcelain") if has_git else None,
                   "files_sha256":hashes,"python":platform.python_version(),
                   "packages":{x:importlib.import_module(x).__version__ for x in ("numpy","scipy","osqp","matplotlib")}})
    else:
        run_eval(args.out,args.part)


if __name__=="__main__":
    main()
