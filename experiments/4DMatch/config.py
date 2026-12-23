"""Defaults for the 4DMatch experiment."""

import sys
from pathlib import Path

# Support direct execution from this directory with an in-place extension build.
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from symmbreak.engine.config import Experiment, default_snapshot  # noqa: E402


def make_cfg():
    return Experiment(
        benchmarks=("4DMatch", "4DLoMatch"),
        dataset_root=ROOT_DIR / "datasets",
        snapshot=default_snapshot(ROOT_DIR),
        output_dir=ROOT_DIR / "output" / "4DMatch",
    )
