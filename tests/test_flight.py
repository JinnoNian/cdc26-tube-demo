"""Independent checks of the public 3-D flight experiment and policy."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_flight_policy as actor
import flight_experiment as flight


def held_out_performance(weights, checkpoint):
    """Roll out the checkpoint using the documented reward and exported plant."""
    test = checkpoint["held_out"]
    rng = np.random.default_rng(test["seed"])
    p, v, target, vref, aref = actor.make_episodes(rng, test["episodes"])
    dt = checkpoint["outer_loop"]["dt_s"]
    retention = checkpoint["outer_loop"]["velocity_retention"]
    cap = checkpoint["action_limit"]
    rewards, errors = [], []
    for k in range(len(target) - 1):
        features = np.stack((target[k] - p, vref[k] - v, aref[k]), axis=1)
        u = np.clip(np.einsum("nfa,fa->na", features, weights), -cap, cap)
        p, v = p + dt * v + (dt**2 / 2) * u, retention * v + dt * u
        errors.append(np.sum((p - target[k + 1]) ** 2, axis=1))
        rewards.append(
            -errors[-1]
            - 0.18 * np.sum((v - vref[k + 1]) ** 2, axis=1)
            - 0.025 * np.sum(u**2, axis=1)
        )
    return np.mean(np.sum(rewards, axis=0)), np.sqrt(np.mean(errors))


class FlightPolicyTest(unittest.TestCase):
    def test_checkpoint_matches_held_out_rollouts(self):
        checkpoint = json.loads((ROOT / "model/waypoint_policy.json").read_text())
        weights = np.asarray(checkpoint["weights"])
        metrics = checkpoint["held_out"]
        for policy, prefix in [(weights, "trained"), (np.zeros_like(weights), "zero")]:
            performance = held_out_performance(policy, checkpoint)
            expected = (
                metrics[prefix + "_policy_mean_return"],
                metrics[prefix + "_policy_position_rmse_m"],
            )
            np.testing.assert_allclose(performance, expected, atol=1e-6, rtol=0)
        self.assertGreater(
            metrics["trained_policy_mean_return"], metrics["zero_policy_mean_return"]
        )


def read_browser_experiment():
    script = (ROOT / "docs/data/flights.js").read_text(encoding="utf-8").strip()
    lhs, rhs = script.split("=", 1)
    if lhs.strip() != "window.FLIGHT_DATA":
        raise ValueError("Flight viewer data must export window.FLIGHT_DATA")
    return json.loads(rhs.rstrip(";"))


class FlightTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_browser_experiment()
        cls.plant = json.loads((ROOT / "model/waypoint_policy.json").read_text())["outer_loop"]

    def test_all_methods_fly_with_identical_disturbances(self):
        """Recover the physical input disturbance from measured state transitions."""
        for bank in (self.data, self.data["longHorizon"]):
            with self.subTest(horizon=bank["horizon"]):
                self.check_traces(bank["flights"])

    def check_traces(self, runs):
        d = self.data
        dt = self.plant["dt_s"]
        retention = self.plant["velocity_retention"]
        self.assertEqual(set(runs), {"rl", "contraction", "open", "euclidean", "exact"})
        reference = np.asarray(runs["rl"]["states"])
        shared = np.asarray(runs["rl"]["gusts"])
        self.assertLessEqual(np.linalg.norm(shared, axis=1).max(), d["model"]["gustBound"] + 1e-8)
        for name, run in runs.items():
            with self.subTest(method=name):
                states, u = (np.asarray(run[k]) for k in ("states", "actions"))
                self.assertEqual(states.shape, reference.shape)
                self.assertEqual(states.shape, (len(u) + 1, 6))
                np.testing.assert_allclose(states[0], reference[0], atol=1e-7)
                p, v = states[:, :3], states[:, 3:]
                np.testing.assert_allclose(run["gusts"], shared, atol=1e-8)
                np.testing.assert_allclose(run["positions"], p, atol=1e-8)
                np.testing.assert_allclose(run["goals"], d["goals"], atol=1e-8)
                wind = (v[1:] - retention * v[:-1]) / dt - u
                np.testing.assert_allclose(wind, shared, atol=2e-5, rtol=0)
                np.testing.assert_allclose(
                    p[1:] - p[:-1], dt * v[:-1] + 0.5 * dt**2 * (u + wind), atol=2e-5, rtol=0
                )
                weights = actor.load_weights()
                references = [flight.reference(i) for i in range(len(u))]
                goal, vref, aref = map(np.array, zip(*references))
                request = (
                    weights[0] * (goal - p[:-1]) + weights[1] * (vref - v[:-1]) + weights[2] * aref
                )
                cap = d["model"]["inputLimit"]
                np.testing.assert_allclose(run["requests"], np.clip(request, -cap, cap), atol=1e-6)
                if name == "rl":
                    np.testing.assert_allclose(u, run["requests"], atol=1e-8)
                bounds = np.array(d["bounds"])
                air = np.any((p < bounds[:, 0] - 1e-7) | (p > bounds[:, 1] + 1e-7), axis=1)
                speed = np.max(abs(v), axis=1) > d["model"]["speedLimit"] + 1e-7
                np.testing.assert_array_equal(run["airspaceViolated"], air)
                np.testing.assert_array_equal(run["violated"], speed | air)
                np.testing.assert_array_equal(
                    run["inputViolated"], np.max(abs(u), axis=1) > cap + 1e-7
                )

    def test_terminal_invariance_and_every_initial_anchor(self):
        d = self.data
        model = d["model"]
        a, b, k, m = [np.array(model[key]) for key in ("axisA", "axisB", "axisK", "axisM")]
        c = a + np.outer(b, k)
        t = np.linalg.cholesky(m).T
        rho = np.linalg.norm(t @ c @ np.linalg.inv(t), 2)
        noise = model["gustBound"] * np.linalg.norm(t @ b)
        r = model["terminalRadius"]
        self.assertAlmostEqual(rho, model["rho"], places=7)
        self.assertLessEqual(rho * r + noise, r)
        dual = np.linalg.inv(m)
        pos_pad = r * np.sqrt(dual[0, 0])
        self.assertLessEqual(r * np.sqrt(dual[1, 1]), model["speedLimit"])
        self.assertLessEqual(r * np.sqrt(k @ dual @ k), model["inputLimit"])
        bounds = np.asarray(d["bounds"])
        start = d["benchmark"]["seedStart"]
        for seed in range(start, start + d["benchmark"]["episodes"]):
            x0, _ = flight.episode(seed, 1)
            np.testing.assert_array_equal(x0[3:], np.zeros(3))
            self.assertTrue(
                np.all((x0[:3] - pos_pad >= bounds[:, 0]) & (x0[:3] + pos_pad <= bounds[:, 1]))
            )
        for name, trace in d["flights"].items():
            if name == "rl":
                continue
            anchors = np.array(trace["anchors"])
            self.assertTrue(
                np.all(
                    (anchors - pos_pad >= bounds[:, 0] - 1e-7)
                    & (anchors + pos_pad <= bounds[:, 1] + 1e-7)
                )
            )

    def test_displayed_position_tubes_fit_the_geofence_at_every_station(self):
        for bank in (self.data, self.data["longHorizon"]):
            with self.subTest(horizon=bank["horizon"]):
                self.check_tubes(bank)

    def check_tubes(self, bank):
        bounds = np.asarray(self.data["bounds"])
        for trace in bank["flights"].values():
            for i, plan in enumerate(trace["plans"]):
                if plan is None:
                    self.assertIn(trace["status"][i], ("terminal", "unfiltered"))
                    continue
                centers = np.asarray(plan["centers"])
                radii = np.asarray(plan["radii"])
                self.assertEqual(len(centers), len(radii))
                self.assertEqual(len(radii), bank["horizon"] + 1 - trace["planAge"][i])
                self.assertTrue(np.all(radii >= 0))
                self.assertTrue(np.all(centers - radii[:, None] >= bounds[:, 0] - 1e-6))
                self.assertTrue(np.all(centers + radii[:, None] <= bounds[:, 1] + 1e-6))
                np.testing.assert_allclose(centers[-1], trace["anchors"][i], atol=1e-7)
                error = np.linalg.norm(np.array(trace["positions"][i]) - centers[0])
                self.assertLessEqual(error, radii[0] + 1e-6)

    def test_no_fresh_initial_certificate_keeps_the_known_hover_backup(self):
        d, model = self.data["longHorizon"], self.data["model"]
        n = d["horizon"]
        m, k = np.array(model["axisM"]), np.array(model["axisK"])
        for method in ("open", "euclidean"):
            run = d["flights"][method]
            # Check the sufficient test that precludes a new plan, then verify
            # the actually executed actions, states, anchor and reported counts.
            self.assertGreater(flight.margins(method, n)[-1], model["terminalRadius"])
            self.assertEqual(set(run["status"]), {"terminal"})
            x = np.asarray(run["states"])
            anchor = np.asarray(run["anchors"])
            np.testing.assert_allclose(anchor - x[0, :3], 0, atol=1e-8)
            error = (x - np.r_[x[0, :3], np.zeros(3)]).reshape(-1, 2, 3)
            size = np.sqrt(np.einsum("nfa,fg,nga->n", error, m, error))
            self.assertLessEqual(size.max(), model["terminalRadius"])
            np.testing.assert_allclose(
                error[:-1].transpose(0, 2, 1) @ k, np.asarray(run["actions"]), atol=1e-7
            )
            metric = d["benchmark"]["metrics"][method]
            self.assertEqual(metric["freshCount"], 0)
            self.assertEqual(metric["terminalCount"], metric["calls"])
            self.assertEqual(metric["violationEpisodes"], 0)

    def test_stored_plan_and_terminal_control_survive_a_solver_outage(self):
        d = self.data
        n = d["horizon"]
        k = np.array(d["model"]["axisK"])
        m = np.array(d["model"]["axisM"])
        for name in ("contraction", "open", "euclidean", "exact"):
            # Force an outage after four fresh steps and keep flying after tail exhaustion.
            last = 3
            length = last + n + 6
            trace = flight.run_flight(
                name, n, d["seed"], steps=length, skip_steps=range(last + 1, length)
            )
            self.assertEqual(
                trace["status"][last:], ["fresh"] + ["backup"] * (n - 1) + ["terminal"] * 6
            )
            anchor = trace["anchors"][last]
            np.testing.assert_allclose(trace["anchors"][last:] - anchor, 0, atol=1e-8)
            self.assertFalse(trace["violated"].any() or trace["inputViolated"].any())
            xs, us = flight.planner(name, n).solve(trace["states"][last], trace["requests"][last])
            np.testing.assert_allclose(xs[-1], np.r_[anchor, np.zeros(3)], atol=7e-6)
            for j in range(n):
                error = (trace["states"][last + j] - xs[j]).reshape(2, 3)
                applied = us[j] if name == "open" else us[j] + k @ error
                np.testing.assert_allclose(applied, trace["actions"][last + j], atol=7e-6)
            terminal = (trace["states"][last + n :] - np.r_[anchor, np.zeros(3)]).reshape(-1, 2, 3)
            sizes = np.sqrt(np.einsum("nfa,fg,nga->n", terminal, m, terminal))
            self.assertLessEqual(sizes.max(), d["model"]["terminalRadius"] + 1e-8)
            np.testing.assert_allclose(
                terminal[:-1].transpose(0, 2, 1) @ k, trace["actions"][last + n :], atol=1e-7
            )

    def test_first_actions_are_projections_and_exact_support_dominates_scalar(self):
        """Reconstruct first-action intervals with independent LPs on an active step."""
        d = self.data
        n = d["horizon"]
        model = d["model"]
        c = flight.C
        directions = np.vstack((np.eye(2), flight.K))
        offsets = np.zeros((3, n + 1))
        for j in range(n):
            impulse = np.linalg.matrix_power(c, j) @ flight.B
            offsets[:, j + 1] = offsets[:, j] + model["gustBound"] * abs(directions @ impulse)
        np.testing.assert_allclose(offsets, flight.margins("exact", n)[:3], atol=1e-12)
        self.assertTrue(np.all(offsets <= np.array(flight.margins("contraction", n)[:3]) + 1e-12))
        for name in ("contraction", "open", "euclidean", "exact"):
            qp = flight.planner(name, n)
            run = d["flights"][name]
            u, requests = (np.asarray(run[key]) for key in ("actions", "requests"))
            fresh = np.where(np.array(run["status"]) == "fresh")[0]
            i = fresh[np.argmax(np.linalg.norm(u[fresh] - requests[fresh], axis=1))]
            lo, hi = qp.bounds(np.asarray(run["states"][i]))
            direction = np.eye(n)[0]
            for a in range(3):
                bounds = dict(
                    A_ub=np.vstack([qp.G[:-1], -qp.G[:-1]]),
                    b_ub=np.r_[hi[a, :-1], -lo[a, :-1]],
                    A_eq=qp.G[-1:],
                    b_eq=lo[a, -1:],
                    bounds=(None, None),
                    method="highs",
                )
                umin, umax = (linprog(sign * direction, **bounds) for sign in (1, -1))
                self.assertTrue(umin.success and umax.success)
                projected = np.clip(requests[i, a], umin.fun, -umax.fun)
                self.assertAlmostEqual(projected, u[i, a], places=4)


if __name__ == "__main__":
    unittest.main()
