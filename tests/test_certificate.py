"""Reconstruct the certificate from the actual dataset loaded by the website."""

import json
import unittest
from pathlib import Path

import numpy as np


DATA_DIR = Path(__file__).resolve().parents[1] / "docs" / "data"


class ExportedCertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((DATA_DIR / "experiment.json").read_text(encoding="utf-8"))

    def test_browser_uses_same_data(self):
        js = (DATA_DIR / "experiment.js").read_text(encoding="utf-8").strip()
        self.assertTrue(js.startswith("window.TUBE_DATA=") and js.endswith(";"))
        self.assertEqual(json.loads(js[len("window.TUBE_DATA="):-1]), self.data)

    def test_rendered_rings_and_face_margins(self):
        d = self.data
        walls = np.asarray(d["model"]["wallNormals"])
        metric = np.asarray(d["model"]["M"])
        centers = np.asarray(d["centers"])
        route = np.asarray(d["route"])
        rings = np.asarray(d["rings"])
        eps = np.asarray(d["radii"])
        np.testing.assert_allclose(rings[:, :, 0], np.broadcast_to(centers[:, :1], rings.shape[:2]))
        offsets = rings[:, :, 1:] - centers[:, None, 1:]
        norms = np.sqrt(np.einsum("nki,ij,nkj->nk", offsets, metric, offsets))
        np.testing.assert_allclose(norms, np.broadcast_to(eps[:, None], norms.shape), atol=3e-9)
        support = np.sqrt(np.einsum("ki,ij,kj->k", walls, np.linalg.inv(metric), walls))
        position = np.einsum("ki,ji->kj", centers[:, 1:] - route[:, 1:], walls)
        room = np.asarray(d["halfWidths"])[:, None] - position - eps[:, None] * support
        np.testing.assert_allclose(room.min(axis=1), d["wallClearance"], atol=4e-9)
        self.assertEqual(int(room.min(axis=1).argmin()), d["filter"]["limitingStep"])

    def test_sampled_disturbances_follow_model(self):
        d = self.data
        plant, gain, metric = (np.asarray(d["model"][key]) for key in ("A", "K", "M"))
        eps = np.asarray(d["radii"])
        route = np.asarray(d["route"])[:, 1:]
        nominal = np.asarray(d["centers"])[:, 1:] - route
        feedforward = np.asarray(d["nominalInputs"])
        for trajectory, exported_error in zip(d["rollouts"], d["rolloutErrors"]):
            actual = np.asarray(trajectory)[:, 1:] - route
            error = actual - nominal
            control = feedforward + error[:-1] @ gain.T
            disturbance = actual[1:] - actual[:-1] @ plant.T - control
            magnitude = np.sqrt(np.einsum("ki,ij,kj->k", disturbance, metric, disturbance))
            self.assertLessEqual(float(magnitude.max()), d["params"]["wbar"] + 4e-9)
            self.assertLessEqual(float(abs(control).max()), d["model"]["inputLimit"] + 4e-9)
            error_norm = np.sqrt(np.einsum("ki,ij,kj->k", error, metric, error))
            np.testing.assert_allclose(error_norm, exported_error, atol=4e-9)
            self.assertTrue(np.all(error_norm <= eps + 4e-9))


if __name__ == "__main__":
    unittest.main()
