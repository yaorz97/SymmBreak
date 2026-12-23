import tempfile
import unittest
from pathlib import Path

import numpy as np

from symmbreak.datasets import Benchmark
from tools.build_pairs import build_pairs, mean_residual


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_filtered_splits_and_order(self):
        for name, split in [("4dmatch", "4DMatch-F"), ("4dlomatch", "4DLoMatch-F")]:
            folder = self.root / "4DMatch" / split / "sequence"
            folder.mkdir(parents=True)
            for key in ["b", "a"]:
                np.savez(
                    folder / f"{key}.npz",
                    s_pc=np.ones((8, 3)),
                    t_pc=np.zeros((6, 3)),
                    rot=np.eye(3),
                    trans=np.arange(3).reshape(3, 1),
                    s2t_flow=np.ones((8, 3)),
                )
            dataset = Benchmark(self.root, name)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0].key, "sequence/a.npz")
            np.testing.assert_array_equal(dataset[0].transform[:3, 3], [0, 1, 2])
            self.assertEqual(dataset[0].source.dtype, np.float32)

    def mpc(self, name, legacy=False):
        folder = self.root / "nonrigid" / name
        (folder / "data").mkdir(parents=True)
        np.save(folder / "reg_pairs.npy", np.array([[0, 0, 1], [0, 1, 2]]))
        pcs = np.arange(3 * 5 * 3).reshape(3, 5, 3)
        flows = pcs[None, :] - pcs[:, None]
        if legacy:
            matrix = np.empty((3, 3), dtype=object)
            for i, j in np.ndindex(3, 3):
                matrix[i, j] = flows[i, j]
            flows = matrix
        np.savez(folder / "data" / "0000.npz", pcs=pcs, flows=flows)
        return folder

    def test_cape(self):
        self.mpc("mpc-cape")
        data = Benchmark(self.root, "cape")
        self.assertEqual(len(data), 2)
        for pair in data:
            np.testing.assert_array_equal(pair.source + pair.flow, pair.target)
            np.testing.assert_array_equal(pair.transform, np.eye(4))

    def test_deepdeform_reads_legacy_flows_by_default(self):
        self.mpc("mpc-dd", legacy=True)
        data = Benchmark(self.root, "deepdeform")
        np.testing.assert_array_equal(data[1].flow, np.full((5, 3), 15))

    def test_cape_rejects_object_arrays(self):
        folder = self.mpc("mpc-cape", legacy=True)
        with self.assertRaisesRegex(ValueError, "Object arrays"):
            Benchmark(self.root, "cape")[0]
        with self.assertRaisesRegex(ValueError, "Object arrays"):
            build_pairs(folder, "cape")

    def test_deepdeform_manifest_rejects_object_arrays(self):
        folder = self.mpc("mpc-dd")
        np.save(folder / "reg_pairs.npy", np.array([[0, 0, 1]], dtype=object))
        with self.assertRaisesRegex(ValueError, "Object arrays"):
            Benchmark(self.root, "deepdeform")

    def test_build_pairs_reads_legacy_deepdeform_scenes(self):
        folder = self.root / "nonrigid" / "mpc-dd"
        (folder / "data").mkdir(parents=True)
        points = np.eye(3, dtype=np.float32)
        flows = np.empty((2, 2), dtype=object)
        flows[0, 1] = points.copy()
        np.savez(
            folder / "data" / "0000.npz",
            pcs=np.stack([points, 2 * points]),
            flows=flows,
            flow_masks=np.ones((2, 2, 3), dtype=bool),
        )
        np.testing.assert_array_equal(build_pairs(folder, "deepdeform"), [[0, 0, 1]])

    def test_deepdeform_uses_every_manifest_row_in_order(self):
        folder = self.mpc("mpc-dd")
        np.save(folder / "dd_valid_indices.npy", np.array([False, True]))
        data = Benchmark(self.root, "deepdeform")
        self.assertEqual(data.protocol, "reg_pairs")
        self.assertEqual([pair.key for pair in data], ["0000/0-1", "0000/1-2"])

        np.save(folder / "reg_pairs.npy", [[0, 1, 2], [0, 0, 2], [0, 0, 1]])
        data = Benchmark(self.root, "deepdeform")
        self.assertEqual([pair.key for pair in data], ["0000/1-2", "0000/0-2", "0000/0-1"])

    def test_rigid_filter(self):
        src = np.eye(3)
        flow = np.full_like(src, 3.0)
        self.assertLess(mean_residual(src, flow), 1e-5)
        flow[0] += 1.0
        self.assertGreater(mean_residual(src, flow), 0.1)

    def test_missing_split(self):
        with self.assertRaises(ValueError):
            Benchmark(self.root, "4dmatch")
