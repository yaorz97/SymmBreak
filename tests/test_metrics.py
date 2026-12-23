import unittest

import torch

from symmbreak.engine.metrics import score_pair


class MetricTests(unittest.TestCase):
    def test_transform_after_flow(self):
        source = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        flow = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        transform = torch.tensor(
            [
                [0.0, -1.0, 0.0, 2.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        warped = torch.tensor([[1.0, 2.0, 0.0], [2.0, 2.0, 0.0]])
        self.assertEqual(
            score_pair(source, warped, flow, transform), dict(EPE=0.0, AccS=1.0, AccR=1.0, OR=0.0)
        )

    def test_thresholds_and_zero_motion(self):
        source = torch.zeros(4, 3, dtype=torch.float64)
        flow = source.clone()
        pred = source.clone()
        pred[:, 0] = torch.tensor([0.0, 0.024, 0.025, 0.05], dtype=torch.float64)
        scores = score_pair(source, pred, flow, torch.eye(4, dtype=torch.float64))
        self.assertAlmostEqual(scores["EPE"], 0.099 / 4)
        self.assertEqual(scores["AccS"], 0.5)
        self.assertEqual(scores["AccR"], 0.75)
        self.assertEqual(scores["OR"], 0.75)

    def test_relative_acceptance(self):
        source = torch.zeros(2, 3)
        truth = torch.tensor([[10.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        pred = torch.tensor([[10.1, 0.0, 0.0], [1.4, 0.0, 0.0]])
        scores = score_pair(source, pred, truth, torch.eye(4))
        for k in ("AccS", "AccR", "OR"):
            self.assertEqual(scores[k], 0.5)

    def test_nonfinite_prediction_rejected(self):
        points = torch.zeros(1, 3)
        with self.assertRaises(ValueError):
            score_pair(points, points + float("nan"), points, torch.eye(4))
