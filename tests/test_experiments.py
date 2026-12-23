"""Exercise the public experiment scripts without PyTorch or a GPU."""

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from symmbreak.engine.config import default_snapshot
from symmbreak.engine.evaluator import aggregate

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_cli(self, *args, cwd=ROOT):
        return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)

    def test_snapshot_precedence(self):
        paths = [self.root / folder / "symmbreak.pth.tar" for folder in ("weights", "pretrain")]
        self.assertEqual(default_snapshot(self.root), paths[1])
        for path in paths:
            path.parent.mkdir()
            path.touch()
            self.assertEqual(default_snapshot(self.root), path)

    def test_4dmatch_split_from_experiment_directory(self):
        folder = self.root / "4DMatch" / "4DLoMatch-F" / "example"
        folder.mkdir(parents=True)
        points = np.ones((30, 3))
        np.savez(
            folder / "pair.npz",
            s_pc=points,
            t_pc=points,
            rot=np.eye(3),
            trans=np.zeros(3),
            s2t_flow=points,
        )
        result = self.run_cli(
            "test.py",
            "--benchmark",
            "4DLoMatch",
            "--data-root",
            str(self.root),
            "--check-data",
            "--snapshot",
            "unused.pth.tar",
            cwd=ROOT / "experiments/4DMatch",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("4DLoMatch-F", result.stdout)

    def test_mpc_scripts_from_repository_root(self):
        for dataset, name in [("CAPE", "mpc-cape"), ("DeepDeform", "mpc-dd")]:
            folder = self.root / "nonrigid" / name
            (folder / "data").mkdir(parents=True)
            np.save(folder / "reg_pairs.npy", [[0, 0, 1]])
            flows = np.zeros((2, 2, 4, 3))
            if dataset == "DeepDeform":
                flows = flows.astype(object)
            np.savez(folder / "data" / "0000.npz", pcs=np.ones((2, 4, 3)), flows=flows)
            result = self.run_cli(
                f"experiments/{dataset}/test.py", "--data-root", str(self.root), "--check-data"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("0000/0-1", result.stdout)
            if dataset == "DeepDeform":
                self.assertNotIn("WARNING", result.stdout)

    def test_wrong_benchmark_is_rejected(self):
        result = self.run_cli("experiments/CAPE/test.py", "--benchmark", "DeepDeform")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)

    def test_demo_requires_both_clouds(self):
        result = self.run_cli("experiments/4DMatch/demo.py", "--src_file", "source.npy")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--ref_file", result.stderr)


class AggregationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.csv = self.folder / "pairs.csv"
        self.header = "index,pair,points,matches,identity_init,EPE,AccS,AccR,OR\n"
        self.a = "7,a,10,1,False,0.10,0,0.5,1\n"
        self.b = "8,b,90,1,True,0.50,1,1,0\n"
        self.csv.write_text(self.header + self.a + self.b)
        self.meta = dict(
            dataset="cape",
            pairs=2,
            available=10,
            start_index=7,
            paper_count=11288,
            pair_ids_sha256=hashlib.sha256(b"a\nb\n").hexdigest(),
        )

    def test_equal_pair_weights(self):
        summary = aggregate(self.folder, self.meta)
        self.assertEqual(summary["metrics"], {"EPE": 0.3, "AccS": 0.5, "AccR": 0.75, "OR": 0.5})
        self.assertEqual(summary["identity_initializations"], 1)

    def test_missing_duplicate_reordered_and_changed_ids(self):
        for rows in [
            self.a,
            self.a + self.a,
            self.b + self.a,
            self.a + self.b.replace(",b,", ",a,"),
            self.a + self.b.replace(",b,", ",c,"),
        ]:
            with self.subTest(rows=rows):
                self.csv.write_text(self.header + rows)
                with self.assertRaises(ValueError):
                    aggregate(self.folder, self.meta)

    def test_invalid_metrics(self):
        for row in [
            self.a.replace("0.10", "nan"),
            self.a.replace("0.10", "-1"),
            self.a.replace("0.5", "1.1"),
        ]:
            self.csv.write_text(self.header + row + self.b)
            with self.assertRaises(ValueError):
                aggregate(self.folder, self.meta)

    def test_invalid_pair_range(self):
        with self.assertRaisesRegex(ValueError, "Invalid pair range"):
            aggregate(self.folder, dict(self.meta, start_index=9))
