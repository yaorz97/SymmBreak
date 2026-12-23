"""Small, CPU-only checks of the geometry and matching conventions."""

import unittest

import torch

from symmbreak.modules.embedding import VolumetricPositionEncoding
from symmbreak.modules.geometry.se3 import apply_transform
from symmbreak.modules.layers.matching import match_nodes
from symmbreak.modules.ops.procrustes import weighted_procrustes


class GeometryTests(unittest.TestCase):
    def test_weighted_fit(self):
        source = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
        )
        target = source[:, [1, 0, 2]] * torch.tensor([-1.0, 1.0, 1.0]) + torch.tensor(
            [0.1, 0.2, 0.3]
        )
        target[-1] = 10
        T = weighted_procrustes(
            source, target, weights=torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]), return_transform=True
        )
        torch.testing.assert_close(
            apply_transform(source[:-1], T), target[:-1], atol=5e-6, rtol=0.0
        )
        self.assertAlmostEqual(float(torch.det(T[:3, :3])), 1.0, places=5)

    def test_patch_and_cloud_encoding_agree(self):
        enc = VolumetricPositionEncoding(feature_dim=24, voxel_size=0.01)
        points = torch.arange(36).reshape(12, 3).float() / 100
        torch.testing.assert_close(enc(points), enc(points[None])[0])

    def test_mask_and_fallback(self):
        feats = torch.eye(4)
        keep = torch.tensor([True, False, True, False])
        ref, src, scores = match_nodes(feats, feats, keep, keep, adaptive=True)
        self.assertEqual(len(scores), 4)
        self.assertTrue(keep[ref].all() and keep[src].all())
        self.assertTrue((ref[:2] == src[:2]).all())
