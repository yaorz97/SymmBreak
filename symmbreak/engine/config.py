"""Experiment defaults. Explicit CLI paths are relative to the caller's directory."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


def default_snapshot(root):
    preferred = root / "pretrain" / "symmbreak.pth.tar"
    legacy = root / "weights" / preferred.name
    return legacy if not preferred.is_file() and legacy.is_file() else preferred


@dataclass(frozen=True)
class Experiment:
    benchmarks: Tuple[str, ...]
    dataset_root: Path
    snapshot: Path
    output_dir: Path
    seed: int = 7351

    def add_benchmark(self, parser):
        parser.add_argument(
            "--benchmark",
            type=str.lower,
            choices=[name.lower() for name in self.benchmarks],
            default=self.benchmarks[0].lower(),
            help="Select " + " or ".join(self.benchmarks) + " (case insensitive)",
        )
