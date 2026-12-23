"""Small integration checks for builds with the native extension installed."""

import importlib.util
import unittest

import torch

native = importlib.util.find_spec("symmbreak._native") is not None
has_deps = all(importlib.util.find_spec(name) is not None for name in ("torch_scatter", "pykeops"))


@unittest.skipUnless(native, "Build the native extension first")
class SamplingTests(unittest.TestCase):
    def test_voxel_centroids_and_nodes(self):
        from symmbreak import _native

        pts = torch.tensor([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.1, 0.0, 0.0]])
        coarse = _native.grid_subsample(pts, 0.05)
        torch.testing.assert_close(coarse[:, 0].sort().values, torch.tensor([0.005, 0.1]))
        self.assertEqual(_native.sample_nodes(pts, 0.08).tolist(), [0, 2])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_nearest_neighbor(self):
        from symmbreak import _native

        pts = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.4, 0.0, 0.0]], device="cuda")
        self.assertEqual(_native.knn_indices(pts, pts, 2).tolist(), [[0, 1], [1, 0], [2, 1]])
        with self.assertRaises(RuntimeError):
            _native.knn_indices(pts, pts, 101)


@unittest.skipUnless(has_deps, "Requires the full inference environment")
class GraphTests(unittest.TestCase):
    def test_stable_ties(self):
        from symmbreak.modules.registration import best_hypotheses

        inliers = torch.tensor([[1, 0], [1, 0], [1, 0], [1, 1]], dtype=torch.bool)
        groups = torch.tensor([0, 0, 1, 1])
        rates, indices = best_hypotheses(inliers, groups, 3, stable_ties=True)
        self.assertEqual(indices[:2].tolist(), [0, 3])
        self.assertEqual(rates.tolist(), [0.5, 1.0, 0.0])
