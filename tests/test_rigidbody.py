"""Regression checks for the supplemental nonlinear simulation."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rigidbody_validation import GRAVITY, MIXER, Quadrotor


class RigidBodyTests(unittest.TestCase):
    def test_hover_equilibrium(self):
        sim = Quadrotor()
        initial = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
        actual = initial.copy()
        for _ in range(8):
            actual = sim(actual, np.zeros(3), np.zeros(3), 0.2)
        np.testing.assert_allclose(actual, initial, atol=1e-12)
        np.testing.assert_allclose(MIXER @ sim.rotors, [GRAVITY, 0.0, 0.0, 0.0], atol=1e-12)

    def test_force_tracks_all_axes_through_attitude(self):
        result = []
        for substep in (0.01, 0.005):
            sim = Quadrotor(substep)
            actual = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
            for _ in range(8):
                actual = sim(actual, np.array([1.0, -0.8, 0.6]), np.zeros(3), 0.2)
            np.testing.assert_allclose(np.linalg.norm(sim.quaternions, axis=1), 1.0, atol=1e-12)
            self.assertGreater(sim.peak_tilt, np.deg2rad(5.0))
            self.assertTrue(np.all(np.sign(actual[3:]) == [1, -1, 1]))
            result.append(actual)
        np.testing.assert_allclose(result[0], result[1], atol=0.005)

    def test_public_rigid_replay_uses_matched_actual_trajectory(self):
        import flight_experiment as fx

        path = fx.ROOT / "docs/data/rigidbody.js"
        contents = path.read_text(encoding="utf-8").strip()
        header, payload = contents.split("=", 1)
        self.assertEqual(header.strip(), "window.RIGID_FLIGHT")
        data = json.loads(payload.rstrip(";"))
        for config in (data, data["longHorizon"]):
            comparison = config["flights"]["rl"]
            for name, flight in config["flights"].items():
                np.testing.assert_array_equal(flight["gusts"], comparison["gusts"])
                np.testing.assert_array_equal(flight["initialState"], comparison["initialState"])
                p = np.asarray(flight["positions"])
                self.assertEqual(p.shape, (fx.STEPS + 1, 3))
                np.testing.assert_allclose(
                    np.linalg.norm(flight["quaternions"], axis=1), 1.0, atol=2e-8
                )
                expected = np.asarray(
                    [
                        fx.outer_step(x, a, np.zeros(3))
                        for x, a in zip(np.asarray(flight["states"])[:-1], flight["actions"])
                    ]
                )
                residuals = np.asarray(flight["states"])[1:] - expected
                norms = np.array([fx.metric_norm(e) for e in residuals])
                np.testing.assert_allclose(
                    norms.max(), flight["physics"]["peakMetricResidual"], atol=2e-7
                )
                self.assertEqual(
                    int((norms > fx.WM + 1e-7).sum()), flight["physics"]["outsideMetricBoundSteps"]
                )
                self.assertEqual(flight["physics"]["integratedSubsteps"], 20 * fx.STEPS)
            self.assertTrue(config["commandClip"])
        for key in ("matchedUnguarded", "matchedUnguardedLong"):
            self.assertTrue(data[key]["commandClip"])
            self.assertEqual(data[key]["seedStart"], data["seed"])
            self.assertEqual(data[key]["initialOffset"], data["initialOffset"])


if __name__ == "__main__":
    unittest.main()
