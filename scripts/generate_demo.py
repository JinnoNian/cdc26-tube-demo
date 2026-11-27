"""Generate the precomputed 3D corridor illustration for the interactive viewer.

Run from any directory with Python 3.9+ and NumPy. No solver or network is
needed. The first coordinate is prescribed progress. The two uncertain
transverse coordinates evolve under a discrete-time linear tracking model.
"""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HORIZON = 48
SEED = 2026
RHO = 0.90
WBAR = 0.083
REQUEST = 2.36
INPUT_LIMIT = 0.90
TERMINAL_NOMINAL_RADIUS = 0.18
SPIN = 0.30
GATE_STEPS = [6, 13, 20, 26, 34, 41, 48]


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def unit_circle(angles):
    return np.column_stack([np.cos(angles), np.sin(angles)])


def radius_series(multiplier, forcing, horizon):
    values = np.zeros(horizon + 1)
    for k in range(horizon):
        values[k + 1] = multiplier * values[k] + forcing
    return values


def geometry(progress):
    t = progress / 16
    phase = 2 * np.pi * 1.12 * t - 0.84
    route = np.column_stack([
        2.40 * np.sin(phase) + 0.45 * np.sin(3.40 * np.pi * t + 0.35),
        2.20 + 1.48 * np.cos(phase) + 0.48 * np.sin(3.05 * np.pi * t - 0.48) + 0.40 * t,
    ])
    # A smooth lateral excursion shared by all candidate backup plans.
    shape = np.sin(np.pi * t)[:, None] * unit_circle(0.48 + 0.39 * np.sin(2 * np.pi * t))
    shape[[0, -1]] = 0
    clearance = 1.88 - 0.24 * np.exp(-((t - 0.56) / 0.16) ** 2) + 0.10 * np.cos(2 * np.pi * t)
    return route, shape, clearance


def feasible_amplitude(rows, request):
    """Project a scalar request onto the exact interval from all inequalities."""
    lower, upper = -np.inf, np.inf
    lower_face = upper_face = None
    for step, label, slope, allowance in rows:
        if abs(slope) < 1e-14:
            if allowance < 0:
                raise ValueError("This plan family has no feasible member.")
            continue
        limit = allowance / slope
        if slope > 0 and limit < upper:
            upper, upper_face = limit, (step, label)
        if slope < 0 and limit > lower:
            lower, lower_face = limit, (step, label)
    if lower > upper:
        raise ValueError("This plan family has no feasible member.")
    active = upper_face if request > upper else lower_face if request < lower else (None, None)
    return float(np.clip(request, lower, upper)), active, (lower, upper)


def build():
    n = HORIZON
    progress = np.linspace(0, 16, n + 1)
    route, shape, width = geometry(progress)
    # e = T v, so ||e||_M = ||v||_2, M = T^{-T} T^{-1}.
    # C is exactly a rotation by SPIN times RHO in the v coordinates.
    transform = rotation(0.54) @ np.diag([1.44, 0.73])
    inverse = np.linalg.inv(transform)
    metric = inverse.T @ inverse
    stable = RHO * transform @ rotation(SPIN) @ inverse
    plant = np.array([[1.045, 0.12], [-0.04, 1.005]])
    gain = stable - plant
    eps = radius_series(RHO, WBAR, n)
    eps_inf = WBAR / (1 - RHO)
    euclidean_factor = np.linalg.norm(stable, 2)
    semi_major = np.linalg.norm(transform, 2)
    wbar_euclidean = semi_major * WBAR
    euclidean = radius_series(euclidean_factor, wbar_euclidean, n)

    # An octagon's eight vertices lie halfway between its unit face normals.
    angles = np.arange(8) * np.pi / 4
    walls = unit_circle(angles)
    vertices = unit_circle(angles + np.pi / 8) / np.cos(np.pi / 8)
    corridor_tube = route[:, None, :] + width[:, None, None] * vertices
    input_rows = np.vstack((np.eye(2), -np.eye(2)))
    wall_support = np.linalg.norm(walls @ transform, axis=1)
    input_support = np.linalg.norm(input_rows @ gain @ transform, axis=1)
    input_shape = shape[1:] - shape[:-1] @ plant.T
    wall_slope = np.einsum("ki,ji->kj", shape, walls)
    input_slope = input_shape @ input_rows.T
    wall_allowance = width[:, None] - eps[:, None] * wall_support
    input_allowance = INPUT_LIMIT - eps[:-1, None] * input_support
    constraints = [(k, "wall", a, b) for k in range(n + 1)
                   for a, b in zip(wall_slope[k], wall_allowance[k])]
    constraints.extend((k, "input", a, b) for k in range(n)
                       for a, b in zip(input_slope[k], input_allowance[k]))
    amplitude, active, interval = feasible_amplitude(constraints, REQUEST)
    local_nominal = amplitude * shape
    nominal_inputs = amplitude * input_shape
    centers = route + local_nominal
    wall_slack = wall_allowance - amplitude * wall_slope
    input_slack = input_allowance - amplitude * input_slope
    proposed_slack = wall_allowance - REQUEST * wall_slope

    def at_stations(values):
        return np.column_stack([progress, values])

    def rings_3d(values):
        stations = np.broadcast_to(progress[:, None, None], (*values.shape[:2], 1))
        return np.concatenate([stations, values], axis=2)

    circle = unit_circle(np.arange(64) * (2 * np.pi / 64))
    envelope = centers[:, None, :] + eps[:, None, None] * (circle @ transform.T)
    gates_3d = rings_3d(corridor_tube)
    rollouts = []
    errors = []
    max_input = 0
    max_disturbance = 0
    rng = np.random.default_rng(SEED)
    # Persistent bounded disturbances nearly follow the contracting rotation.
    # Independent phases separate the paths while preserving smooth motion.
    for j in range(12):
        phase = 2 * np.pi * j / 12 + rng.uniform(-0.08, 0.08)
        phase_drift = rng.uniform(-0.055, 0.055)
        amplitude_scale = rng.uniform(0.68, 0.96)
        actual = np.zeros_like(local_nominal)
        for k in range(n):
            direction = phase + (SPIN + phase_drift) * k + 0.23 * np.sin(0.19 * k + phase)
            strength = WBAR * amplitude_scale * (0.89 + 0.11 * np.sin(0.15 * k + j))
            disturbance = strength * transform @ np.array([np.cos(direction), np.sin(direction)])
            feedback_input = nominal_inputs[k] + gain @ (actual[k] - local_nominal[k])
            actual[k + 1] = plant @ actual[k] + feedback_input + disturbance
            max_input = max(max_input, np.max(abs(feedback_input)))
            max_disturbance = max(max_disturbance, np.linalg.norm(inverse @ disturbance))
        metric_error = np.linalg.norm((actual - local_nominal) @ inverse.T, axis=1)
        if np.any(metric_error > eps + 1e-12) or np.any(np.einsum("ki,ji->kj", actual, walls) > width[:, None] + 1e-12):
            raise ValueError("A realization violates the sample-time certificate.")
        rollouts.append(at_stations(route + actual))
        errors.append(metric_error)

    # Beyond the final station the corridor and reference stay fixed. Under
    # u = K r, the nominal terminal M-ball is invariant and supports eps_inf.
    terminal_radius = TERMINAL_NOMINAL_RADIUS + eps_inf
    terminal_wall_slack = width[-1] - terminal_radius * max(wall_support)
    terminal_input_slack = INPUT_LIMIT - terminal_radius * max(input_support)
    contraction_check = np.linalg.norm(inverse @ stable @ transform, 2)
    np.testing.assert_allclose(contraction_check, RHO, atol=1e-13)
    np.testing.assert_allclose(eps, eps_inf * (1 - RHO ** np.arange(n + 1)), atol=1e-13)
    np.testing.assert_allclose(local_nominal[:-1] @ plant.T + nominal_inputs, local_nominal[1:], atol=1e-13)
    np.testing.assert_allclose(inverse @ local_nominal[-1], [0, 0], atol=1e-13)
    if min(wall_slack.min(), input_slack.min(), terminal_wall_slack, terminal_input_slack) < -1e-12:
        raise ValueError("The nominal plan or terminal certificate is infeasible.")
    if max_input > INPUT_LIMIT + 1e-12 or max_disturbance > WBAR + 1e-12:
        raise ValueError("A realization violates the input or disturbance limit.")

    return {
        "version": 1,
        "params": {"rho": RHO, "wbar": WBAR, "limit": eps_inf, "horizon": n,
                   "euclideanFactor": euclidean_factor, "wbarEuclidean": wbar_euclidean,
                   "physicalLimit": semi_major * eps_inf, "seed": SEED},
        "model": {"A": plant, "K": gain, "M": metric, "T": transform,
                  "closedLoop": stable, "inputLimit": INPUT_LIMIT, "wallNormals": walls,
                  "wallSupport": wall_support, "inputSupport": input_support,
                  "terminalNominalRadius": TERMINAL_NOMINAL_RADIUS, "terminalTrueRadius": terminal_radius,
                  "terminalWallSlack": terminal_wall_slack, "terminalInputSlack": terminal_input_slack},
        "filter": {"proposedAmplitude": REQUEST, "certifiedAmplitude": amplitude,
                   "feasibleAmplitudeInterval": np.array(interval), "limitingStep": active[0],
                   "limitingConstraint": active[1], "minimumWallClearance": max(0.0, wall_slack.min()),
                   "minimumInputSlack": input_slack.min(), "requestedWallClearance": proposed_slack.min(),
                   "requestedFirstInput": REQUEST * input_shape[0], "certifiedFirstInput": nominal_inputs[0]},
        "centers": at_stations(centers), "route": at_stations(route), "corridor": gates_3d,
        "proposedCenters": at_stations(route + REQUEST * shape), "rings": rings_3d(envelope),
        "gates": [{"step": k, "center": [progress[k], *route[k]], "ring": gates_3d[k],
                   "clearance": max(0.0, wall_slack[k].min())} for k in GATE_STEPS],
        "radii": eps, "physicalRadii": semi_major * eps, "euclideanRadii": euclidean,
        "rollouts": np.array(rollouts), "rolloutErrors": np.array(errors),
        "wallClearance": np.maximum(0.0, wall_slack.min(axis=1)),
        "inputSlack": input_slack.min(axis=1), "nominalInputs": nominal_inputs,
        "halfWidths": width,
    }


def json_ready(value):
    if isinstance(value, np.ndarray):
        return np.round(value, 9).tolist()
    if isinstance(value, (float, np.floating)):
        return round(float(value), 9)
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "data")
    args = parser.parse_args()
    data = json_ready(build())
    content = json.dumps(data, allow_nan=False, separators=(",", ":"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "experiment.json").write_text(content + "\n", encoding="utf-8")
    (args.out / "experiment.js").write_text("window.TUBE_DATA=" + content + ";\n", encoding="utf-8")
    print(f"Generated {data['params']['horizon']} steps and {len(data['rollouts'])} disturbed rollouts.")
    print(f"Certified amplitude {data['filter']['certifiedAmplitude']:.4f} "
          f"from request {REQUEST:.2f}; limiting {data['filter']['limitingConstraint']} "
          f"at step {data['filter']['limitingStep']}.")


if __name__ == "__main__":
    main()
