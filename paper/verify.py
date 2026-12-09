"""Check the archived files and the headline numbers of the paper. Standard library only.

    python paper/verify.py

Nothing is recomputed and nothing is written. Use paper/reproduce.py for a fresh run.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
R1 = HERE / "extension" / "round1"
R2 = HERE / "extension" / "round2"
DEMO = Path(os.environ.get("CDC2026_DEMO_SOURCE", HERE.parent)).resolve()
IGNORED = {"__pycache__", ".DS_Store"}
failures = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        failures.append(message)


def manifest():
    listed = read(HERE / "MANIFEST.json")["files"]
    for name, entry in listed.items():
        path = HERE / name
        if not path.is_file():
            failures.append(f"missing file: {name}")
        elif sha(path) != entry["sha256"]:
            failures.append(f"changed file: {name}")
    present = {p.relative_to(HERE).as_posix() for root in ("sim", "extension", "tables")
               for p in (HERE / root).rglob("*") if p.is_file() and not IGNORED.intersection(p.parts)}
    for name in sorted(present - set(listed)):
        failures.append(f"file not in MANIFEST.json: {name}")
    return len(listed)


def registration():
    """The hashes that extension/round2/experiment/formal.py checks before it runs."""
    registered = read(R2 / "experiment/preregistration.json")
    count = 0
    for root, key in ((R2 / "experiment", "frozen_sha256"), (R1, "R1_sha256"), (HERE / "sim", "original_sha256")):
        for name, digest in registered[key].items():
            check(sha(root / name) == digest, f"registered input changed: {(root / name).relative_to(HERE)}")
            count += 1
    check(sha(R2 / "experiment/preregistration.json") == read(R2 / "experiment/data/run.json")["registration_sha256"],
          "experiment/data/run.json does not refer to this preregistration.json")
    return count


def flight_sources():
    """The simulator, planner and policy that produced the archived flight records."""
    recorded = read(R1 / "demo/verified/provenance.json")["files_sha256"]
    names = ("scripts/train_flight_policy.py", "scripts/flight_experiment.py",
             "scripts/rigidbody_validation.py", "model/waypoint_policy.json")
    for name in names:
        path = DEMO / name
        if not path.is_file():
            failures.append(f"flight source not found: {path}")
        else:
            check(sha(path) == recorded[name], f"flight source differs from the archived record: {name}")
    check(read(R2 / "flight/results/provenance.json")["source_sha256"] ==
          {name: recorded[name] for name in names[1:]}, "flight/results/provenance.json names other sources")
    return len(names)


def headline():
    static = {(q["N"], q["method"]): q for q in rows(R2 / "experiment/data/static_summary.csv")}
    for key, expected in ((("2", "S0T0"), (990, 368381)), (("2", "S0T1"), (1202, 592157)),
                          (("10", "S0T1"), (1900, 1613854)), (("10", "S1T1"), (1932, 1660414)),
                          (("10", "S2T1"), (1935, 1664150))):
        found = (int(static[key]["fresh"]), int(static[key]["pairs"]))
        check(found == expected, f"static count N={key[0]} {key[1]}: {found}, expected {expected}")
    ablation = [(int(static["10", m]["fresh"]), f'{float(static["10", m]["width_mean"]):.4f}') for m in ("AT1", "IT1", "XT1")]
    check(ablation == [(1920, "16.3464"), (1923, "16.4247"), (1923, "16.5050")], f"metric ablation at N=10: {ablation}")
    check(int(static["10", "XT1"]["pairs"]) - int(static["10", "IT1"]["pairs"]) == 8047,
          "cross-propagation should certify 8,047 more pairs than the independent bank")

    contrasts = {(q["N"], q["new"], q["old"]): q for q in rows(R2 / "experiment/data/contrasts.csv")}
    for key, expected in ((("2", "S0T1", "S0T0"), ("-0.47393", "-0.50518", "-0.44413", 62)),
                          (("10", "S1T1", "S0T1"), ("-0.01531", "-0.01994", "-0.01060", 100)),
                          (("10", "S2T1", "S1T1"), ("-0.00303", "-0.00499", "-0.00122", 100)),
                          (("10", "XT1", "IT1"), ("-0.00296", "-0.00538", "-0.00062", 100))):
        q = contrasts[key]
        found = tuple(f"{float(q[k]):.5f}" for k in ("difference", "lower95", "upper95")) + (int(q["n_paired"]),)
        check(found == expected, f"paired difference {key}: {found}, expected {expected}")
    check(int(contrasts["10", "S2T1", "S1T1"]["episodes_deteriorate"]) == 16,
          "S2T1 should increase intervention in 16 of the 100 paired episodes at N=10")

    closed = rows(R2 / "experiment/data/closed_summary.csv")
    check(len(closed) == 36, "closed_summary.csv should have 36 rows")
    for column, expected in (("executed_steps", 478350), ("tail", 2920), ("fresh", 475430),
                             ("terminal", 0), ("certificate_loss", 0), ("safety_violations", 0),
                             ("domain_violations", 0), ("input_violations", 0)):
        found = sum(int(q[column]) for q in closed)
        check(found == expected, f"closed-loop total {column}: {found}, expected {expected}")
    short = next(q for q in closed if (q["N"], q["method"]) == ("2", "S0T1"))
    found = (int(short["init_failed"]), int(short["fresh_failure_after_init"]), int(short["tail"]))
    check(found == (26, 468, 468), f"S0T1 at N=2, initialization failures and failed fresh attempts: {found}")

    stress = rows(R2 / "experiment/data/stress.csv")
    modes = [q["mode"] for q in stress]
    check((modes.count("fresh"), modes.count("tail"), modes.count("terminal")) == (134, 11, 5),
          "planning-outage trace should have 134 fresh, 11 stored-plan and 5 terminal updates")
    check(modes[10:19] == ["tail"] * 9 and modes[19:24] == ["terminal"] * 5 and modes[24] == "fresh",
          "planning-outage trace: updates 10-18 stored plan, 19-23 terminal feedback, 24 fresh")

    independent = read(R2 / "review/results/independent.json")
    check((independent["compared_labels"], independent["mismatches"]) == (240240, 0),
          "independent implementation: 240,240 labels and no mismatch")
    regression = read(R2 / "experiment/historical_regression.json")
    check(regression["full_grid_labels_checked"] == 48048000 and
          not any(q["mismatched_pairs"] for q in regression["comparisons"]),
          "historical regression: 48,048,000 labels and no mismatch")

    gate = {(q["N"], q["terminal"], q["first_S1_barrier_rejection_age"]): int(q["S2_only_labels"])
            for q in rows(R2 / "experiment/vertex_analysis/first_S1_gate.csv")}
    check([gate["10", "T1", str(k)] for k in (1, 2, 3, 4)] == [133, 715, 1661, 1227],
          "first rejected stage of the 3,736 additional pairs")
    changed = {(q["N"], q["terminal"]): q for q in rows(R2 / "experiment/vertex_analysis/changed_states.csv")}["10", "T1"]
    found = tuple(int(changed[k]) for k in ("changed_states", "gained_labels", "extra_fresh_states"))
    check(found == (561, 3736, 3), f"pairs gained by the vertex test at N=10: {found}, expected (561, 3736, 3)")

    geometry = read(R2 / "theory_geometry/geometry_audit.json")
    check(len(geometry["outside_region"]["true_vertices"]) == 8, "eight-vertex counterexample")

    residual = {q["case"]: q for q in rows(R2 / "flight/results/residual_summary.csv")}
    for case, expected in (("rigid_guarded", (575, 640, 640)), ("rigid_unguarded", (581, 640, 640))):
        q = residual[case]
        found = (int(q["M_exceeds"]), int(q["off_image_steps"]), int(q["steps"]))
        check(found == expected, f"flight residual counts {case}: {found}, expected {expected}")
    terminal = read(R2 / "flight/results/terminal_gate.json")
    check(6.410 < terminal["M_ball_radius"] < 6.411, "uniform rigid-body residual bound below 6.411")
    flights = [q for q in rows(R2 / "flight/results/per_flight.csv") if q["method"] == "contraction"]
    crossings = {case: sum(int(q["geofence"]) for q in flights if q["case"] == case)
                 for case in ("rigid_guarded", "rigid_unguarded")}
    check(crossings == {"rigid_guarded": 0, "rigid_unguarded": 8}, f"geofence crossings {crossings}")

    fixed = {(q["method"], q["reference"]): q for q in rows(R1 / "pendulum/control_data/intervention_ci.csv")}
    q = fixed["cross", "independent"]
    found = (int(q["n_paired"]), f'{float(q["lower95"]):.5f}', f'{float(q["upper95"]):.5f}')
    check(found == (50, "-0.00487", "0.00139"), f"fixed-terminal interval, seeds 1000-1049: {found}")
    holdout = read(R1 / "window/holdout/summary.json")
    found = tuple(f"{v:.5f}" for v in holdout["independent"]["paired_bootstrap_95pct"])
    check(found == ("-0.00582", "0.00025"), f"fixed-terminal interval, seeds 24000-24049: {found}")
    check(holdout["window2"]["paired_bootstrap_95pct"][0] > 0,
          "two-step disturbance-history comparator should reduce intervention relative to cross-propagation")

    outer = {q["method"]: q["summaries"] for q in read(R1 / "demo/verified/outer_compare.json")
             if q["horizon"] == 12}
    found = tuple((outer[m]["freshCount"], f'{outer[m]["rmsTrackingError"]:.3f}', f'{outer[m]["meanIntervention"]:.3f}')
                  for m in ("contraction", "exact"))
    check(found == ((1920, "0.353", "0.668"), (1920, "0.342", "0.644")), f"six-state flight summary {found}")
    policy = read(R1 / "demo/verified/policy_check.json")
    check(policy["checkpoint_equal"] and policy["best_validation_iteration"] == 59,
          "retrained policy equals the stored checkpoint, selected at iteration 59")


if __name__ == "__main__":
    files = manifest()
    registered = registration()
    sources = flight_sources()
    headline()
    if failures:
        print("\n".join(failures))
        raise SystemExit(f"{len(failures)} check(s) failed")
    print(f"{files} archived files match MANIFEST.json")
    print(f"{registered} registered inputs and {sources} flight sources match their recorded hashes")
    print("Headline pendulum, metric-ablation, geometry and flight numbers match the paper")
