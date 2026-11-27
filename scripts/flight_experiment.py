"""Paired RL flights with four finite-horizon robust predictive safety filters.

The six-state near-hover position loop accepts a 3-D virtual acceleration.
For a fixed measured state, horizon and tightening, the nominal QP projects
its learned action onto all certifiable first actions. All future actions
are free decision variables. A plan terminates at rest at a free, admissible
hover anchor. The prior certified plan covers a failed or skipped solve.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog

from train_flight_policy import policy_action

ROOT = Path(__file__).resolve().parents[1]
DT = 0.20
DECAY = 0.96
STEPS = 80
HORIZON = 9
FIRST_SEED = 4200
EPISODES = 24
BOUNDS = np.array([[-4.8, 4.8], [-3.5, 3.5], [0.5, 4.5]])
SPEED = 3.0
INPUT = 3.0
WIND = 0.18
GUARD = 2e-5
A = np.array([[1.0, DT], [0.0, DECAY]])
B = np.array([DT**2 / 2, DT])
K = np.array([-3.0, -2.0])
C = A + np.outer(B, K)
# The conjugate eigenvectors supply real coordinates in which C is a scaled
# rotation. Normalize S so the physical position support of its unit ball is 1 m.
eigenvalues, eigenvectors = np.linalg.eig(C)
S = np.column_stack([eigenvectors[:, 0].real, eigenvectors[:, 0].imag])
S /= np.linalg.norm(S[0])
INV_S = np.linalg.inv(S)
M = INV_S.T @ INV_S
RHO = np.linalg.norm(INV_S @ C @ S, 2)
WM = WIND * np.linalg.norm(INV_S @ B)
POS_SUP, VEL_SUP = np.linalg.norm(S, axis=1)
INPUT_SUP = np.linalg.norm(K @ S)
# Common terminal RPI ball centered at a hover anchor. This is the largest
# uniform admissible radius after the numerical guard, limited by the actuator.
TERMINAL_RADIUS = min(
    (INPUT - GUARD) / INPUT_SUP,
    (SPEED - GUARD) / VEL_SUP,
    (np.min(np.diff(BOUNDS, axis=1)) / 2 - GUARD) / POS_SUP,
)
ANCHOR_PAD = TERMINAL_RADIUS * POS_SUP
METHODS = {
    "rl": "RL only",
    "contraction": "Contraction PSF",
    "open": "Open-loop Lipschitz",
    "euclidean": "Same-feedback Euclidean",
    "exact": "Exact-support tube MPC",
}
WAYPOINTS = np.array(
    [
        [-3.0, -1.8, 1.70],
        [-0.6, -2.8, 2.85],
        [5.55, 0.70, 3.65],
        [1.8, 4.10, 2.20],
        [-2.7, 1.85, 3.80],
        [-2.9, -1.8, 1.65],
    ]
)


def reference(k):
    """Smooth fixed-time waypoint request in world coordinates."""
    if k >= STEPS:
        return WAYPOINTS[-1].copy(), np.zeros(3), np.zeros(3)
    leg_length = STEPS // (len(WAYPOINTS) - 1)
    leg = k // leg_length
    t = (k % leg_length) / leg_length
    blend = 10 * t**3 - 15 * t**4 + 6 * t**5
    duration = leg_length * DT
    slope = 30 * t * t * (1 - t) ** 2 / duration
    curvature = 60 * t * (1 - t) * (1 - 2 * t) / duration**2
    delta = WAYPOINTS[leg + 1] - WAYPOINTS[leg]
    return WAYPOINTS[leg] + delta * blend, delta * slope, delta * curvature


def episode(seed, steps):
    rng = np.random.default_rng(seed)
    position = WAYPOINTS[0] + rng.uniform(-0.12, 0.12, 3)
    state = np.r_[position, np.zeros(3)]
    if np.min(np.minimum(position - BOUNDS[:, 0], BOUNDS[:, 1] - position)) < ANCHOR_PAD:
        raise ValueError("Initial hover anchor is outside the certified anchor set.")
    # Persistent seeded gust direction plus short-scale variation, always in W.
    wind = np.zeros((steps, 3))
    direction = rng.normal(size=3)
    for k in range(steps):
        direction = 0.83 * direction + 0.38 * rng.normal(size=3)
        wind[k] = WIND * rng.uniform(0.45, 1.0) * direction / max(np.linalg.norm(direction), 1e-15)
    return state, wind


def outer_step(x, u, gust, dt=DT):
    return np.r_[x[:3] + dt * x[3:] + 0.5 * dt**2 * (u + gust), DECAY * x[3:] + dt * (u + gust)]


def metric_norm(x):
    return np.linalg.norm(INV_S @ np.asarray(x).reshape(2, 3))


def radius(gain, noise, n):
    out = np.zeros(n + 1)
    for i in range(n):
        out[i + 1] = gain * out[i] + noise
    return out


@lru_cache(maxsize=None)
def margins(method, n):
    # C, M, B have identical transverse-axis blocks. Support along any
    # unit spatial direction is therefore the same as along the first axis.
    if method == "exact":
        dirs = np.stack([np.eye(2)[0], np.eye(2)[1], K])
        out = np.zeros((3, n + 1))
        impulse = B.copy()
        for i in range(n):
            out[:, i + 1] = out[:, i] + WIND * np.abs(dirs @ impulse)
            impulse = C @ impulse
        # Shared sufficient terminal metric-ball test. Exact face supports
        # are used for all polyhedral state/input constraints along the plan.
        return (*out, radius(RHO, WM, n)[-1])
    if method == "euclidean":
        eps = radius(np.linalg.norm(C, 2), WIND * np.linalg.norm(B), n)
        return eps, eps, np.linalg.norm(K) * eps, np.linalg.norm(INV_S, 2) * eps[-1]
    gain = RHO if method == "contraction" else np.linalg.norm(INV_S @ A @ S, 2)
    eps = radius(gain, WM, n)
    tightening = INPUT_SUP if method == "contraction" else 0.0
    return POS_SUP * eps, VEL_SUP * eps, tightening * eps, eps[-1]


class Planner:
    """Condensed convex QP, separable by axis. Variable ordering is axis-major."""

    def __init__(self, method, n, reserves=(0.0, 0.0, 0.0)):
        self.method, self.n = method, n
        position_reserve, speed_reserve, input_reserve = reserves
        self.bounds_xyz = BOUNDS + np.array([position_reserve, -position_reserve])
        self.speed_limit = SPEED - speed_reserve
        self.input_limit = INPUT - input_reserve
        if (
            min(reserves) < 0
            or self.speed_limit <= GUARD
            or self.input_limit <= GUARD
            or np.min(np.diff(self.bounds_xyz, axis=1)) <= 2 * GUARD
        ):
            raise ValueError("Planning reserves must leave a nonempty room and actuator range.")
        self.terminal_radius = min(
            (self.input_limit - GUARD) / INPUT_SUP,
            (self.speed_limit - GUARD) / VEL_SUP,
            (np.min(np.diff(self.bounds_xyz, axis=1)) / 2 - GUARD) / POS_SUP,
        )
        if self.terminal_radius < WM / (1 - RHO):
            raise ValueError("Planning reserves leave no certified invariant hover region.")
        self.anchor_pad = self.terminal_radius * POS_SUP
        self.pos, self.vel, self.control, end = margins(method, n)
        self.empty = (
            end > self.terminal_radius
            or np.any(self.control[:-1] >= self.input_limit)
            or np.any(self.vel >= self.speed_limit)
        )
        if self.empty:
            return
        self.Px = np.array([np.linalg.matrix_power(A, k) for k in range(1, n + 1)])
        self.pair = np.zeros((n, 2, n))
        for k in range(n):
            for j in range(k + 1):
                self.pair[k, :, j] = np.linalg.matrix_power(A, k - j) @ B
        U, V = self.pair[:, 0, :], self.pair[:, 1, :]
        # Rows: input (including first), position, velocity, terminal hover.
        self.G = np.vstack([np.eye(n), U, V, V[-1]])
        first = np.zeros(n)
        first[0] = 1
        self.H = sparse.diags(np.tile(first, 3), format="csc")
        self.G3 = sparse.kron(sparse.eye(3), sparse.csc_matrix(self.G), format="csc")
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=self.H,
            q=np.zeros(3 * n),
            A=self.G3,
            l=np.full(self.G3.shape[0], -1.0),
            u=np.full(self.G3.shape[0], 1.0),
            eps_abs=1e-7,
            eps_rel=1e-7,
            max_iter=7000,
            verbose=False,
            adaptive_rho=True,
            warm_starting=False,
            polishing=False,
        )

    def bounds(self, x):
        n = self.n
        ballistic = self.Px @ x.reshape(2, 3)
        xt = self.pos[1:].copy()
        xt[-1] = max(xt[-1], self.anchor_pad)
        low_pos = self.bounds_xyz[:, 0] + xt[:, None] + GUARD - ballistic[:, 0, :]
        hi_pos = self.bounds_xyz[:, 1] - xt[:, None] - GUARD - ballistic[:, 0, :]
        low_v = -self.speed_limit + self.vel[1:, None] + GUARD - ballistic[:, 1, :]
        hi_v = self.speed_limit - self.vel[1:, None] - GUARD - ballistic[:, 1, :]
        limit = np.broadcast_to((self.input_limit - self.control[:n] - GUARD)[:, None], (n, 3))
        terminal = -ballistic[-1, 1, :][None]
        lo = np.vstack([-limit, low_pos, low_v, terminal]).T.copy()
        hi = np.vstack([limit, hi_pos, hi_v, terminal]).T.copy()
        return lo, hi

    def lp_projection(self, lo, hi, request):
        """Fallback for solver iteration/accuracy limits, with exact 1-D projection.

        The first-action set is a Cartesian product of intervals. Two LP
        witnesses for each interval can be interpolated to reconstruct a tail.
        """
        n = self.n
        controls = []
        g = np.vstack([self.G[n:-1], -self.G[n:-1]])
        cost = np.zeros(n)
        cost[0] = 1.0
        for axis in range(3):
            kwargs = dict(
                A_ub=g,
                b_ub=np.r_[hi[axis, n:-1], -lo[axis, n:-1]],
                A_eq=self.G[-1:],
                b_eq=lo[axis, -1:],
                bounds=list(zip(lo[axis, :n], hi[axis, :n])),
                method="highs",
            )
            lower = linprog(cost, **kwargs)
            if lower.status == 2:
                return None
            upper = linprog(-cost, **kwargs)
            if not lower.success or not upper.success:
                raise RuntimeError("Independent LP fallback did not settle feasibility.")
            gap = upper.x[0] - lower.x[0]
            mix = (
                float(np.clip((request[axis] - lower.x[0]) / gap, 0.0, 1.0)) if gap > 1e-10 else 0.0
            )
            controls.append((1 - mix) * lower.x + mix * upper.x)
        return np.array(controls)

    def solve(self, x, request):
        if (
            self.empty
            or np.any(x[:3] < self.bounds_xyz[:, 0] - 1e-8)
            or np.any(x[:3] > self.bounds_xyz[:, 1] + 1e-8)
            or np.max(abs(x[3:])) > self.speed_limit + 1e-8
        ):
            return None
        lo, hi = self.bounds(x)
        if np.any(lo > hi):
            return None
        q = np.zeros((3, self.n))
        q[:, 0] = -request
        self.solver.update(l=lo.ravel(), u=hi.ravel(), q=q.ravel())
        result = self.solver.solve(raise_error=False)
        if result.info.status == "primal infeasible":
            return None
        controls = result.x.reshape(3, self.n) if result.info.status == "solved" else None
        if controls is not None:
            y = controls @ self.G.T
            if max(np.max(lo - y), np.max(y - hi)) > GUARD / 4:
                controls = None
        if controls is None:
            controls = self.lp_projection(lo, hi, request)
            if controls is None:
                return None
        pair = self.Px @ x.reshape(2, 3) + self.pair @ controls.T
        return np.vstack([x, pair.reshape(self.n, 6)]), controls.T.copy()


@lru_cache(maxsize=None)
def planner(method, n, reserves=(0.0, 0.0, 0.0)):
    return Planner(method, n, reserves)


def run_flight(
    method,
    horizon,
    seed,
    steps=STEPS,
    plant_step=None,
    skip_steps=(),
    with_plans=True,
    reserves=(0.0, 0.0, 0.0),
    initial_offset=None,
    clip_applied=False,
):
    state, gusts = episode(seed, steps)
    if initial_offset is not None:
        state[:3] += np.asarray(initial_offset)
    enforce_command_limit = clip_applied or any(reserves)
    unclipped = []
    initial = state.copy()
    stepper = plant_step or outer_step
    anchor = state[:3].copy()
    stored = None
    age = 0
    states, calls, requests, actions, plans, anchors, ages = [state.copy()], [], [], [], [], [], []
    if method != "rl":
        qp = planner(method, horizon, tuple(reserves))
        if np.any(anchor < qp.bounds_xyz[:, 0] + qp.anchor_pad) or np.any(
            anchor > qp.bounds_xyz[:, 1] - qp.anchor_pad
        ):
            raise ValueError("Initial hover is outside the admissible set of terminal anchors.")
    for k in range(steps):
        goal, velocity, acceleration = reference(k)
        request = policy_action(state, goal, goal_velocity=velocity, feedforward=acceleration)
        if method == "rl":
            action, status, vis = request.copy(), "unfiltered", None
        else:
            fresh = None if k in skip_steps else qp.solve(state, request)
            if fresh is not None:
                stored = fresh
                anchor = fresh[0][-1, :3].copy()
                age = 0
            if stored is not None and age < horizon:
                xs, us = stored
                error = (state - xs[age]).reshape(2, 3)
                correction = K @ error if method != "open" else np.zeros(3)
                action = us[age] + correction
                status = "fresh" if fresh is not None else "backup"
                vis = {"centers": xs[age:, :3], "radii": qp.pos[age:]} if with_plans else None
            else:
                action = K @ (state - np.r_[anchor, np.zeros(3)]).reshape(2, 3)
                status, vis = "terminal", None
        if enforce_command_limit:
            # In the empirical transfer experiment measured errors may exceed
            # the certified model's envelope; record the requested feedback
            # separately before enforcing the real command interface limit.
            unclipped.append(action.copy())
            action = np.clip(action, -INPUT, INPUT)
        calls.append(status)
        requests.append(request)
        actions.append(action)
        anchors.append(anchor.copy())
        ages.append(age)
        plans.append(vis)
        state = np.asarray(stepper(state, action, gusts[k], DT))
        states.append(state.copy())
        age += 1
    states, actions, requests = np.asarray(states), np.asarray(actions), np.asarray(requests)
    air = np.any(
        (states[:, :3] < BOUNDS[:, 0] - 1e-7) | (states[:, :3] > BOUNDS[:, 1] + 1e-7), axis=1
    )
    violation = air | (np.max(abs(states[:, 3:]), axis=1) > SPEED + 1e-7)
    violations_u = np.max(abs(actions), axis=1) > INPUT + 1e-7
    goals = np.array([reference(k)[0] for k in range(steps + 1)])
    return {
        "positions": states[:, :3],
        "states": states,
        "requests": requests,
        "actions": actions,
        "violated": violation,
        "airspaceViolated": air,
        "inputViolated": violations_u,
        "goals": goals,
        "status": calls,
        "plans": plans,
        "anchors": np.array(anchors),
        **({"unclippedActions": np.array(unclipped)} if enforce_command_limit else {}),
        "planAge": ages,
        "gusts": gusts,
        "initialState": initial,
        "seed": seed,
    }


def summarize(flights, is_filter):
    modes = np.array([f["status"] for f in flights])
    total = modes.size
    fresh = int(np.sum(modes == "fresh"))
    edits = np.concatenate([np.linalg.norm(f["actions"] - f["requests"], axis=1) for f in flights])
    errors = np.vstack([f["positions"][1:] - f["goals"][1:] for f in flights])
    return {
        "freshRate": fresh / total if is_filter else None,
        "freshCount": fresh if is_filter else None,
        "calls": total if is_filter else 0,
        "fallbackCount": int(np.sum((modes == "backup") | (modes == "terminal"))),
        "tailCount": int(np.sum(modes == "backup")),
        "terminalCount": int(np.sum(modes == "terminal")),
        "unchangedCount": int(np.sum(edits <= 0.003)),
        "admissionRate": float(np.mean(edits <= 0.003)),
        "meanIntervention": float(edits.mean()),
        "rmsTrackingError": np.sqrt(np.mean(np.sum(errors**2, axis=1))),
        "violationEpisodes": sum(
            bool(f["violated"].any() or f["inputViolated"].any()) for f in flights
        ),
        "airspaceViolationEpisodes": sum(bool(f["airspaceViolated"].any()) for f in flights),
        "violations": sum(int(np.sum(f["violated"])) for f in flights),
        "inputViolations": sum(int(np.sum(f["inputViolated"])) for f in flights),
    }


def state_bank(count=144):
    """Identical queries for all margins/horizons, independent of each policy's flights."""
    rng = np.random.default_rng(9043)
    positions = rng.uniform(BOUNDS[:, 0] + 0.04, BOUNDS[:, 1] - 0.04, size=(count, 3))
    velocities = rng.uniform(-SPEED + 0.02, SPEED - 0.02, size=(count, 3))
    commands = rng.uniform(-INPUT, INPUT, size=(count, 3))
    return np.column_stack([positions, velocities]), commands


def horizon_sweep():
    states, commands = state_bank()
    out = []
    for n in [3, 5, 7, 8, 9, 10, 11, 12, 16]:
        counts, admitted = {}, {}
        for m in METHODS:
            if m == "rl":
                continue
            qp = planner(m, n)
            solves = [qp.solve(x, u) for x, u in zip(states, commands)]
            counts[m] = sum(sol is not None for sol in solves)
            admitted[m] = sum(
                sol is not None and np.linalg.norm(sol[1][0] - u) <= 0.003
                for sol, u in zip(solves, commands)
            )
        out.append(
            {"horizon": n, "total": len(states), "counts": counts, "admittedCounts": admitted}
        )
    return out


def flight_batch(horizon):
    flights, metrics = {}, {}
    for method in METHODS:
        batch = [
            run_flight(method, horizon, s, with_plans=(s == FIRST_SEED))
            for s in range(FIRST_SEED, FIRST_SEED + EPISODES)
        ]
        flights[method] = batch[0]
        metrics[method] = summarize(batch, method != "rl")
        print(f"N={horizon} {method}:", metrics[method], flush=True)
    return {
        "horizon": horizon,
        "flights": flights,
        "benchmark": {"episodes": EPISODES, "seedStart": FIRST_SEED, "metrics": metrics},
    }


def build():
    short = flight_batch(HORIZON)
    long = flight_batch(12)
    sweep = horizon_sweep()
    return {
        "version": 1,
        "dt": DT,
        "horizon": HORIZON,
        "steps": STEPS,
        "seed": FIRST_SEED,
        "bounds": BOUNDS,
        "methods": [{"id": k, "label": v} for k, v in METHODS.items()],
        "goals": short["flights"]["rl"]["goals"],
        "waypoints": WAYPOINTS,
        "flights": short["flights"],
        "benchmark": short["benchmark"],
        "longHorizon": long,
        "sweep": sweep,
        "scenario": "Three-axis waypoint flight in a box geofence",
        "model": {
            "dt": DT,
            "velocityDecay": DECAY,
            "axisA": A,
            "axisB": B,
            "axisK": K,
            "axisM": M,
            "axisS": S,
            "inputLimit": INPUT,
            "speedLimit": SPEED,
            "gustBound": WIND,
            "terminalRadius": TERMINAL_RADIUS,
            "rho": RHO,
            "openGain": np.linalg.norm(INV_S @ A @ S, 2),
            "euclideanGain": np.linalg.norm(C, 2),
            "metricDisturbance": WM,
            "metricLimit": WM / (1 - RHO),
            "unchangedTolerance": 0.003,
        },
    }


def pack(x):
    if isinstance(x, np.ndarray):
        return pack(x.tolist())
    if isinstance(x, (float, np.floating)):
        return round(float(x), 8)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {k: pack(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [pack(v) for v in x]
    return x


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "flights.js")
    args = cmd.parse_args()
    data = pack(build())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "window.FLIGHT_DATA=" + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n",
        encoding="utf-8",
    )
    print("Wrote", args.out, flush=True)
