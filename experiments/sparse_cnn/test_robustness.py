"""Run with python -m unittest experiments.sparse_cnn.test_robustness from the CNN root."""
import unittest

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from experiments.sparse_cnn.robustness import ROOT, blur, conditions, shift, test_ids as shared_ids, thin


class RobustnessChecks(unittest.TestCase):
    def setUp(self):
        self.maps = np.random.default_rng(42).random((3, 2, 601, 81), dtype=np.float32)
        self.clean = self.maps[:, :, ::10, ::10]

    def test_gain_and_pixel_draws(self):
        runs = {(k, seed): x for k, seed, x in conditions(self.maps)}
        self.assertEqual(len(runs), 50)
        for seed in range(5):
            z = np.random.default_rng(seed).standard_normal((3, 1, 1, 1), dtype=np.float32)
            np.testing.assert_allclose(runs["gain_0.02", seed], self.clean * (1 + .02 * z), atol=2e-7)
            rng = np.random.default_rng(seed)
            for pol in range(2):
                noise = rng.standard_normal((3, 61, 9), dtype=np.float32)
                for sigma in (.001, .005, .01):
                    expected = self.clean[:, pol] + sigma * noise
                    np.testing.assert_array_equal(runs[f"pixel_{sigma}", seed][:, pol], expected)

    def test_thinning_uses_only_retained_inputs(self):
        for axis in (2, 3):
            x = np.arange(self.clean.shape[axis])
            for factor in (2, 4):
                samples = np.take(self.clean, x[::factor], axis=axis)
                expected = interp1d(x[::factor], samples, axis=axis)(x)
                np.testing.assert_allclose(thin(self.clean, axis, factor), expected, atol=1e-7)

    def test_shift_on_native_axes(self):
        for axis, step in ((2, 2), (3, 1)):
            x = np.arange(self.maps.shape[axis]) * step
            for delta in (-step, -.1, .1, step):
                query = np.clip(x + delta, 0, x[-1])
                expected = interp1d(x, self.maps, axis=axis)(query)[:, :, ::10, ::10]
                np.testing.assert_allclose(shift(self.maps, axis, delta), expected, atol=1e-7)

    def test_blur_including_edges(self):
        np.testing.assert_array_equal(blur(self.maps, 0), self.clean)
        for width in (2, 4, 8, 16):
            def filtered(x):
                return gaussian_filter1d(x, width / 2.354820045 / 2, axis=2, mode="constant")
            expected = filtered(self.maps) / filtered(np.ones_like(self.maps))
            np.testing.assert_allclose(blur(self.maps, width), expected[:, :, ::10, ::10], atol=2e-7)

    def test_archived_scores(self):
        import json
        folder = ROOT / "robustness"
        summary = json.loads((folder / "results.json").read_text())["conditions"]
        with np.load(folder / "predictions.npz") as saved:
            np.testing.assert_array_equal(saved["geometry_id"], shared_ids())
            self.assertEqual(len(saved.files), 52)
            for name, entry in summary.items():
                for i, row in enumerate(entry["runs"]):
                    key = name if len(entry["runs"]) == 1 else f"{name}_seed{i}"
                    err = np.abs(saved[key].astype(float) - saved["truth_nm"])
                    self.assertAlmostEqual(row["mae_nm"], err.mean())
                    for t in (5, 10, 20, 50):
                        self.assertAlmostEqual(row[f"within_{t}_pct"], 100 * np.all(err <= t, axis=1).mean())
                for key, mean in entry["mean"].items():
                    scores = [r[key] for r in entry["runs"]]
                    self.assertAlmostEqual(mean, np.mean(scores))
                    if len(scores) > 1:
                        self.assertAlmostEqual(entry["sample_sd"][key], np.std(scores, ddof=1))
