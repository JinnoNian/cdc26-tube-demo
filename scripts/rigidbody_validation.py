"""Nonlinear 3D quadrotor replay of the learned policy and the safety filters.

The six-state planner still observes only position and velocity. The plant has
an additional attitude, angular velocity and four rotor thrust states. All
parameters describe this simulated vehicle only. The results are empirical.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
GRAVITY = 9.81
UP = np.array([0.0, 0.0, 1.0])
POSITION_LOWER = np.array([-4.8, -3.5, 0.5])
POSITION_UPPER = np.array([4.8, 3.5, 4.5])
# Principal inertias per unit mass, in m². The mixer maps per-rotor specific
# thrust (m/s²) to body specific thrust and moment. Opposite rotors share spin.
INERTIA = np.array([0.005, 0.005, 0.009])
ARM_PROJECTION = 0.14 / np.sqrt(2.0)
ROTOR_X = ARM_PROJECTION * np.array([1.0, -1.0, -1.0, 1.0])
ROTOR_Y = ARM_PROJECTION * np.array([1.0, 1.0, -1.0, -1.0])
MIXER = np.array([np.ones(4), ROTOR_Y, -ROTOR_X, 0.017 * np.array([1.0, -1.0, 1.0, -1.0])])
MIXER_INV = np.linalg.inv(MIXER)
MOTOR_TIME = 0.025
MAX_ROTOR_SPECIFIC_THRUST = 6.0
DRAG_RATE = 0.20
ATTITUDE_KP = 180.0
ATTITUDE_KD = 25.0
HELD_OUT_SEED = 8100
GUARDED_INITIAL_OFFSET = (0.0, 0.0, 0.7)


def attitude_target(command):
    """Body axes for thrust along the commanded force and fixed zero yaw."""
    force = command + GRAVITY * UP
    body_z = force / np.linalg.norm(force)
    body_y = np.array([0.0, body_z[2], -body_z[1]])
    body_y /= np.linalg.norm(body_y)
    body_x = np.cross(body_y, body_z)
    return np.column_stack((body_x, body_y, body_z)), force


def position_clearance(position, lower=POSITION_LOWER, upper=POSITION_UPPER):
    """Nearest signed distance to any face of the flight box, in metres."""
    return float(np.min(np.minimum(position - lower, upper - position)))


class Quadrotor:
    """Output-feedback simulation callback for flight_experiment.run_flight."""

    def __init__(self, substep=0.01, position_lower=POSITION_LOWER, position_upper=POSITION_UPPER):
        if substep <= 0:
            raise ValueError("substep must be positive")
        self.substep = substep
        self.lower = np.asarray(position_lower)
        self.upper = np.asarray(position_upper)
        self.rotation = Rotation.identity()
        self.omega = np.zeros(3)
        self.rotors = np.full(4, GRAVITY / 4.0)
        self.quaternions = [self.rotation.as_quat().tolist()]  # x, y, z, w
        self.states = []
        self.commands = []
        self.minimum_clearance = np.inf
        self.peak_tilt = 0.0
        self.substep_violations = 0
        self.substep_count = 0
        self.speed_limit = 3.0
        self.speed_violating_substeps = 0
        self.peak_speed_component = 0.0
        self.saturated_substeps = 0

    def __call__(self, state, command, gust, dt):
        if dt <= 0:
            raise ValueError("dt must be positive")
        position = state[:3].copy()
        velocity = state[3:].copy()
        if not self.states:
            self.states.append(state.copy())
            self.minimum_clearance = position_clearance(position, self.lower, self.upper)
        target, force = attitude_target(np.asarray(command))
        count = int(np.ceil(dt / self.substep))
        h = dt / count
        rotor_fraction = -np.expm1(-h / MOTOR_TIME)
        for _ in range(count):
            matrix = self.rotation.as_matrix()
            relative = matrix.T @ target
            error = 0.5 * np.array(
                [
                    relative[2, 1] - relative[1, 2],
                    relative[0, 2] - relative[2, 0],
                    relative[1, 0] - relative[0, 1],
                ]
            )
            moment = INERTIA * (ATTITUDE_KP * error - ATTITUDE_KD * self.omega)
            demand = MIXER_INV @ np.r_[np.dot(force, matrix[:, 2]), moment]
            clipped = np.clip(demand, 0.0, MAX_ROTOR_SPECIFIC_THRUST)
            self.saturated_substeps += int(np.any(np.abs(demand - clipped) > 1e-10))
            updated_rotors = self.rotors + rotor_fraction * (clipped - self.rotors)
            # Mid-step sampling of force direction and rotor thrust.
            wrench = MIXER @ (0.5 * (self.rotors + updated_rotors))
            omega_dot = (wrench[1:] - np.cross(self.omega, INERTIA * self.omega)) / INERTIA
            omega_mid = self.omega + 0.5 * h * omega_dot
            orientation_mid = self.rotation * Rotation.from_rotvec(0.5 * h * omega_mid)
            acceleration_start = orientation_mid.apply(UP) * wrench[0] - GRAVITY * UP + gust
            velocity_mid = velocity + 0.5 * h * (acceleration_start - DRAG_RATE * velocity)
            position += h * velocity_mid
            velocity += h * (acceleration_start - DRAG_RATE * velocity_mid)
            self.rotation = self.rotation * Rotation.from_rotvec(h * omega_mid)
            self.omega += h * omega_dot
            self.rotors = updated_rotors
            tilt = np.arccos(np.clip(self.rotation.as_matrix()[2, 2], -1.0, 1.0))
            self.peak_tilt = max(self.peak_tilt, float(tilt))
            clearance = position_clearance(position, self.lower, self.upper)
            self.minimum_clearance = min(self.minimum_clearance, clearance)
            self.substep_violations += int(clearance < -1e-8)
            self.substep_count += 1
            component_speed = float(np.max(np.abs(velocity)))
            self.speed_violating_substeps += int(component_speed > self.speed_limit + 1e-8)
            self.peak_speed_component = max(self.peak_speed_component, component_speed)
        next_state = np.r_[position, velocity]
        self.states.append(next_state.copy())
        self.commands.append(np.asarray(command).copy())
        self.quaternions.append(self.rotation.as_quat().tolist())
        return next_state


def residual_audit(sim, a, b, metric, bound_m, wind_limit):
    """Measure violations of both nominal one-step uncertainty descriptions.

    The outer-loop theorem uses an M-ball for contraction; the direction-aware
    comparator uses the smaller image of the admissible wind ball under B.
    A rigid-body integration residual can depart from either uncertainty set.
    """
    states = np.asarray(sim.states)
    command = np.asarray(sim.commands)
    if not len(command):
        return {
            "measuredSteps": 0,
            "metricBound": float(bound_m),
            "peakMetricResidual": None,
            "outsideMetricBoundSteps": 0,
            "outsideWindImageSteps": 0,
        }
    residual = states[1:] - states[:-1] @ a.T - command @ b.T
    norm_m = np.sqrt(np.maximum(0.0, np.einsum("ni,ij,nj->n", residual, metric, residual)))
    effective_wind = np.linalg.lstsq(b, residual.T, rcond=None)[0].T
    outside_image = (np.linalg.norm(residual - effective_wind @ b.T, axis=1) > 1e-7) | (
        np.linalg.norm(effective_wind, axis=1) > wind_limit + 1e-7
    )
    return {
        "measuredSteps": len(command),
        "metricBound": float(bound_m),
        "peakMetricResidual": float(norm_m.max()),
        "outsideMetricBoundSteps": int((norm_m > bound_m + 1e-7).sum()),
        "outsideWindImageSteps": int(outside_image.sum()),
    }


def summarize_physics(sim, audit):
    """Per-run observations; no physical safety certificate is inferred."""
    return dict(
        audit,
        integratedSubsteps=sim.substep_count,
        outsideGeofenceSubsteps=sim.substep_violations,
        closestWallM=float(sim.minimum_clearance) if sim.states else None,
        peakTiltDeg=float(np.degrees(sim.peak_tilt)) if sim.states else None,
        saturatedMotorSubsteps=sim.saturated_substeps,
        speedViolationSubsteps=sim.speed_violating_substeps,
        peakAxisSpeed=float(sim.peak_speed_component),
    )


def aggregate_physics(rows):
    active = [row for row in rows if row["measuredSteps"]]
    return {
        "episodes": len(rows),
        "executedEpisodes": len(active),
        "outsideGeofenceEpisodes": sum(row["outsideGeofenceSubsteps"] > 0 for row in active),
        "outsideGeofenceSubsteps": sum(row["outsideGeofenceSubsteps"] for row in active),
        "speedViolationSubsteps": sum(row["speedViolationSubsteps"] for row in active),
        "speedViolationEpisodes": sum(row["speedViolationSubsteps"] > 0 for row in active),
        "commandClipSteps": sum(row["commandClipSteps"] for row in active),
        "motorSaturationSubsteps": sum(row["saturatedMotorSubsteps"] for row in active),
        "peakAxisSpeed": max((row["peakAxisSpeed"] for row in active), default=None),
        "integratedSubsteps": sum(row["integratedSubsteps"] for row in active),
        "measuredSteps": sum(row["measuredSteps"] for row in active),
        "outsideMetricBoundSteps": sum(row["outsideMetricBoundSteps"] for row in active),
        "outsideWindImageSteps": sum(row["outsideWindImageSteps"] for row in active),
        "peakMetricResidual": max((row["peakMetricResidual"] for row in active), default=None),
        "peakTiltDeg": max((row["peakTiltDeg"] for row in active), default=None),
        "closestWallM": min((row["closestWallM"] for row in active), default=None),
    }


def run_batch(
    episodes, horizon, first_seed, reserves, initial_offset, include_replay=True, clip_applied=False
):
    import flight_experiment as fx

    if episodes < 1:
        raise ValueError("At least one paired episode is required.")
    eye = np.eye(3)
    a = np.kron(fx.A, eye)
    b = np.kron(fx.B[:, None], eye)
    metric = np.kron(fx.M, eye)
    flights, metrics, physics = {}, {}, {}
    for method in fx.METHODS:
        batch, sampled = [], []
        for seed in range(first_seed, first_seed + episodes):
            sim = Quadrotor(position_lower=fx.BOUNDS[:, 0], position_upper=fx.BOUNDS[:, 1])
            display = include_replay and seed == first_seed
            flight = fx.run_flight(
                method,
                horizon,
                seed,
                plant_step=sim,
                with_plans=display,
                reserves=reserves,
                initial_offset=initial_offset,
                clip_applied=clip_applied,
            )
            audit = residual_audit(sim, a, b, metric, fx.WM, fx.WIND)
            recorded = summarize_physics(sim, audit)
            raw_action = flight.get("unclippedActions", flight["actions"])
            recorded["commandClipSteps"] = int(
                np.any(np.abs(raw_action - flight["actions"]) > 1e-8, axis=1).sum()
            )
            sampled.append(recorded)
            batch.append(flight)
            if display:
                flight["quaternions"] = np.asarray(sim.quaternions)[:, [3, 0, 1, 2]]
                flight["physics"] = recorded
                flights[method] = flight
        metrics[method] = fx.summarize(batch, method != "rl")
        physics[method] = aggregate_physics(sampled)
        print(
            method,
            "geofence episodes:",
            physics[method]["outsideGeofenceEpisodes"],
            "peak metric residual:",
            round(physics[method]["peakMetricResidual"], 5),
            "outside M-ball:",
            physics[method]["outsideMetricBoundSteps"],
            flush=True,
        )
    summary = {"episodes": episodes, "seedStart": first_seed, "metrics": metrics}
    if not include_replay:
        return {
            "horizon": horizon,
            "seedStart": first_seed,
            "initialOffset": initial_offset,
            "reserves": list(reserves),
            "commandClip": clip_applied or any(reserves),
            "benchmark": summary,
            "physics": physics,
        }
    return {
        "version": 1,
        "dt": fx.DT,
        "steps": fx.STEPS,
        "seed": first_seed,
        "horizon": horizon,
        "seedStart": first_seed,
        "bounds": fx.BOUNDS,
        "goals": flights["rl"]["goals"],
        "waypoints": fx.WAYPOINTS,
        "flights": flights,
        "methods": [{"id": k, "label": v} for k, v in fx.METHODS.items()],
        "benchmark": summary,
        "initialOffset": initial_offset,
        "reserves": list(reserves),
        "commandClip": clip_applied or any(reserves),
        "physics": physics,
        "quaternionConvention": "wxyz; body to world, world z up",
        "model": {
            "substep": 0.01,
            "rotorTimeConstant": MOTOR_TIME,
            "dragRate": DRAG_RATE,
            "metricDisturbanceBound": fx.WM,
            "windAccelerationBound": fx.WIND,
            "plant": "Nonlinear rigid body with four lagged rotor thrusts",
            "statusMeaning": "QP and stored-plan decisions from the outer-loop predictor",
            "claim": "Empirical model-transfer validation. Residuals include attitude and actuator lag.",
        },
    }


def build(episodes=8):
    import flight_experiment as fx

    # A fixed engineering reserve from the simulated inner-loop response, not
    # an identified upper bound for every rigid-body trajectory. All four
    # filters receive the identical reserve, and the actuator clip is shared.
    tau = ATTITUDE_KD / ATTITUDE_KP + MOTOR_TIME
    reserve = (fx.SPEED * tau + 0.5 * fx.INPUT * tau**2, fx.INPUT * tau, fx.WIND)
    result = run_batch(episodes, fx.HORIZON, HELD_OUT_SEED, reserve, GUARDED_INITIAL_OFFSET)
    result["lagTime"] = tau
    result["longHorizon"] = run_batch(episodes, 12, HELD_OUT_SEED, reserve, GUARDED_INITIAL_OFFSET)
    # Direct-transfer stress case on the original near-hover demo's launch.
    no_guard = (0.0, 0.0, 0.0)
    result["directTransfer"] = run_batch(
        episodes, fx.HORIZON, fx.FIRST_SEED, no_guard, None, include_replay=False
    )
    # Matched physical transfer ablation for attributing differences to the
    # guard: same held-out wind, starts and route as the main nonlinear replay.
    result["matchedUnguarded"] = run_batch(
        episodes,
        fx.HORIZON,
        HELD_OUT_SEED,
        no_guard,
        GUARDED_INITIAL_OFFSET,
        include_replay=True,
        clip_applied=True,
    )
    result["matchedUnguardedLong"] = run_batch(
        episodes,
        12,
        HELD_OUT_SEED,
        no_guard,
        GUARDED_INITIAL_OFFSET,
        include_replay=True,
        clip_applied=True,
    )
    return result


def main():
    from flight_experiment import pack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/data/rigidbody.js")
    args = parser.parse_args()
    result = pack(build(args.episodes))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "window.RIGID_FLIGHT=" + json.dumps(result, allow_nan=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
