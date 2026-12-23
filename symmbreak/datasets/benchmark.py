"""Readers for filtered 4DMatch pairs and SyNoRiM MPC sequences."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = {
    "4dmatch": "4DMatch-F",
    "4dlomatch": "4DLoMatch-F",
    "cape": "mpc-cape",
    "deepdeform": "mpc-dd",
}
PAPER_COUNTS = {"4dmatch": 2590, "4dlomatch": 1175, "cape": 11288, "deepdeform": 1011}


@dataclass
class Pair:
    key: str
    source: np.ndarray
    target: np.ndarray
    flow: np.ndarray
    transform: np.ndarray

    def __post_init__(self):
        for name in ("source", "target", "flow", "transform"):
            array = np.ascontiguousarray(getattr(self, name), dtype=np.float32)
            if name == "transform":
                valid = array.shape == (4, 4)
            else:
                valid = array.ndim == 2 and array.shape[1] == 3 and len(array) > 0
            if not valid or not np.isfinite(array).all():
                raise ValueError(f"{self.key}: invalid {name} of shape {array.shape}")
            setattr(self, name, array)
        if self.flow.shape != self.source.shape:
            raise ValueError(f"{self.key}: one flow vector per source point is required")


class Benchmark:
    def __init__(self, root, name):
        self.name = name
        self.is_4d = name in ("4dmatch", "4dlomatch")
        self.folder = Path(root) / ("4DMatch" if self.is_4d else "nonrigid") / SPLITS[name]
        self._cache = None
        if self.is_4d:
            self.entries = sorted(self.folder.glob("*/*.npz"))
            self.protocol = SPLITS[name]
        else:
            manifest = self.folder / "reg_pairs.npy"
            if not manifest.exists():
                raise FileNotFoundError(
                    f"Missing {manifest}. Use the prepared MPC package or tools/build_pairs.py."
                )
            rows = np.load(manifest, allow_pickle=False)
            if (
                rows.ndim != 2
                or rows.shape[1] != 3
                or rows.dtype.kind not in "iu"
                or (rows < 0).any()
            ):
                raise ValueError(
                    f"Expected non-negative integer (sequence, source, target) rows in {manifest}"
                )
            if (rows[:, 1] == rows[:, 2]).any() or len(np.unique(rows, axis=0)) != len(rows):
                raise ValueError(f"Self-pair or duplicate pair in {manifest}")
            self.protocol = "reg_pairs"
            self.entries = rows
            for seq in np.unique(rows[:, 0]):
                if not self._scene_path(seq).is_file():
                    raise FileNotFoundError(self._scene_path(seq))
        if not len(self.entries):
            raise ValueError(f"No {name} pairs under {self.folder}")

    def _scene_path(self, seq):
        return self.folder / "data" / f"{seq:04d}.npz"

    def __len__(self):
        return len(self.entries)

    def key(self, index):
        row = self.entries[index]
        if self.is_4d:
            return row.relative_to(self.folder).as_posix()
        seq, i, j = row
        return f"{seq:04d}/{i}-{j}"

    def __getitem__(self, index):
        key = self.key(index)
        row = self.entries[index]
        transform = np.eye(4, dtype=np.float32)
        if self.is_4d:
            with np.load(row, allow_pickle=False) as data:
                transform[:3, :3] = data["rot"].reshape(3, 3)
                transform[:3, 3] = data["trans"].reshape(3)
                return Pair(key, data["s_pc"], data["t_pc"], data["s2t_flow"], transform)
        seq, i, j = row
        if self._cache is None or self._cache[0] != seq:
            path = self._scene_path(seq)
            # Legacy MPC-DD scenes store variable-length flows as object arrays.
            with np.load(path, allow_pickle=self.name == "deepdeform") as data:
                self._cache = (seq, data["pcs"], data["flows"])
        _, points, flows = self._cache
        if max(i, j) >= len(points) or flows[i, j] is None:
            raise ValueError(f"{key}: missing frame or flow")
        return Pair(key, points[i], points[j], flows[i, j], transform)
