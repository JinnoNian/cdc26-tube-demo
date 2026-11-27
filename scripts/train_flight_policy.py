"""Train the 3-D waypoint policy with model-free, antithetic random search.

The actor receives position error, velocity error and target acceleration.
There is one learned diagonal gain per feature and spatial axis. Training
uses only episode returns from the simulator to update these nine gains.
The airspace constraints are supplied later to the predictive safety filters.

From the repository root: python scripts/train_flight_policy.py
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


POLICY_PATH = Path(__file__).resolve().parents[1] / "model" / "waypoint_policy.json"
DT = 0.20
VELOCITY_RETENTION = 0.96
ACTION_LIMIT = 3.0
STEPS = 50
TRAIN_SEED = 1977
VALIDATION_SEED = 1597
TEST_SEED = 7131
ITERATIONS = 72
DIRECTIONS = 16
TOP_DIRECTIONS = 8
EPISODES_PER_UPDATE = 32
NOISE = 0.12


def make_episodes(rng, count):
    """Independent 3-D initial states with stationary or moving targets."""
    position = rng.uniform(-2.0, 2.0, size=(count, 3))
    velocity = rng.uniform(-0.8, 0.8, size=(count, 3))
    center = rng.uniform(-2.4, 2.4, size=(count, 3))
    amplitude = rng.uniform(0.5, 1.9, size=(count, 3))
    amplitude[::2] = 0
    omega = rng.uniform(0.25, 0.85, size=(count, 3))
    phase = rng.uniform(0, 2 * np.pi, size=(count, 3))
    time = DT * np.arange(STEPS + 1)[:, None, None]
    angle = time * omega + phase
    goals = center + amplitude * np.sin(angle)
    target_velocity = amplitude * omega * np.cos(angle)
    target_acceleration = -amplitude * omega**2 * np.sin(angle)
    return position, velocity, goals, target_velocity, target_acceleration


def acceleration(weights, position_error, velocity_error, target_acceleration):
    """Features have shape (..., 3); weights have shape (..., 3, 3)."""
    request = (
        weights[..., 0, :] * position_error
        + weights[..., 1, :] * velocity_error
        + weights[..., 2, :] * target_acceleration
    )
    return np.clip(request, -ACTION_LIMIT, ACTION_LIMIT)


def evaluate(policies, episodes):
    """Collect returns for each policy using exactly the same episode batch."""
    p0, v0, goals, goal_velocities, goal_accelerations = episodes
    weights = policies[:, None, :, :]
    position = np.broadcast_to(p0, (len(policies), *p0.shape)).copy()
    velocity = np.broadcast_to(v0, position.shape).copy()
    returns = np.zeros(position.shape[:2])
    squared_distances = np.zeros_like(returns)
    for k in range(STEPS):
        u = acceleration(
            weights, goals[k] - position, goal_velocities[k] - velocity, goal_accelerations[k]
        )
        position = position + DT * velocity + 0.5 * DT**2 * u
        velocity = VELOCITY_RETENTION * velocity + DT * u
        distance2 = np.square(position - goals[k + 1]).sum(axis=-1)
        speed_error2 = np.square(velocity - goal_velocities[k + 1]).sum(axis=-1)
        cost = distance2 + 0.18 * speed_error2 + 0.025 * np.square(u).sum(axis=-1)
        returns -= cost
        squared_distances += distance2
    rmse = np.sqrt(squared_distances.mean(axis=1) / STEPS)
    return returns.mean(axis=1), rmse


def train():
    rng = np.random.default_rng(TRAIN_SEED)
    validation = make_episodes(np.random.default_rng(VALIDATION_SEED), 64)
    weights = np.zeros((3, 3))
    best = weights.copy()
    best_return = evaluate(best[None], validation)[0][0]
    best_iteration = 0
    for iteration in range(ITERATIONS):
        directions = rng.standard_normal((DIRECTIONS, 3, 3))
        candidates = np.concatenate([weights + NOISE * directions, weights - NOISE * directions])
        episodes = make_episodes(rng, EPISODES_PER_UPDATE)
        plus, minus = np.split(evaluate(candidates, episodes)[0], 2)
        top = np.argsort(np.maximum(plus, minus))[-TOP_DIRECTIONS:]
        spread = np.std(np.r_[plus[top], minus[top]])
        if spread > 1e-12:
            # Augmented Random Search selects directions by the better signed
            # return, then weights each direction by its signed return gap.
            alpha = 0.22 * (1 - 0.65 * iteration / ITERATIONS)
            difference = (plus[top] - minus[top])[:, None, None]
            weights += alpha * (difference * directions[top]).mean(axis=0) / spread
        val_return = evaluate(weights[None], validation)[0][0]
        if val_return > best_return:
            best, best_return, best_iteration = weights.copy(), val_return, iteration + 1
    return best, best_iteration


def checkpoint(weights, best_iteration):
    test_count = 128
    held_out = make_episodes(np.random.default_rng(TEST_SEED), test_count)
    policies = np.stack([np.zeros_like(weights), weights])
    mean_return, rmse = evaluate(policies, held_out)
    return {
        "version": 1,
        "algorithm": "Augmented Random Search (antithetic episodic policy search)",
        "observation": [
            "goal - position [m]",
            "goal_velocity - velocity [m/s]",
            "goal_acceleration [m/s^2]",
        ],
        "weights": np.round(weights, 12).tolist(),
        "action": "3D acceleration [m/s^2], clipped componentwise",
        "action_limit": ACTION_LIMIT,
        "outer_loop": {
            "dt_s": DT,
            "velocity_retention": VELOCITY_RETENTION,
            "position_action_coefficient": 0.5 * DT**2,
            "velocity_action_coefficient": DT,
        },
        "training": {
            "seed": TRAIN_SEED,
            "validation_seed": VALIDATION_SEED,
            "iterations": ITERATIONS,
            "directions": DIRECTIONS,
            "top_directions": TOP_DIRECTIONS,
            "episodes_per_candidate": EPISODES_PER_UPDATE,
            "steps_per_episode": STEPS,
            "exploration_scale": NOISE,
            "best_validation_iteration": best_iteration,
            "feedback": "undiscounted return from unconstrained tracking episodes",
        },
        "held_out": {
            "seed": TEST_SEED,
            "episodes": test_count,
            "zero_policy_mean_return": round(float(mean_return[0]), 6),
            "trained_policy_mean_return": round(float(mean_return[1]), 6),
            "zero_policy_position_rmse_m": round(float(rmse[0]), 6),
            "trained_policy_position_rmse_m": round(float(rmse[1]), 6),
        },
    }


@lru_cache(maxsize=1)
def load_weights():
    with POLICY_PATH.open(encoding="utf-8") as handle:
        data = json.load(handle)
    weights = np.asarray(data["weights"], dtype=float)
    if data["version"] != 1 or weights.shape != (3, 3) or not np.isfinite(weights).all():
        raise ValueError("Invalid waypoint policy checkpoint")
    weights.setflags(write=False)
    return weights


def policy_action(state, goal, *, goal_velocity=None, feedforward=None):
    """Return the RL acceleration proposal. State order is [px,py,pz,vx,vy,vz]."""
    state = np.asarray(state, dtype=float)
    target_velocity = np.zeros(3) if goal_velocity is None else np.asarray(goal_velocity)
    target_acceleration = np.zeros(3) if feedforward is None else np.asarray(feedforward)
    return acceleration(
        load_weights(),
        np.asarray(goal) - state[..., :3],
        target_velocity - state[..., 3:],
        target_acceleration,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=POLICY_PATH)
    args = parser.parse_args()
    weights, iteration = train()
    data = checkpoint(weights, iteration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(data["held_out"], indent=2))


if __name__ == "__main__":
    main()
