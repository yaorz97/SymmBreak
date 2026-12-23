"""Build the 10 cm CAPE or 5 cm DeepDeform candidate list from SyNoRiM scenes."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from tqdm import tqdm


def mean_residual(source, flow, mask=None):
    """Least-squares proper rigid fit, followed by mean pointwise residual."""
    if mask is not None:
        source = source[mask]
        flow = flow[mask]
    if len(source) < 3:
        raise ValueError("At least three valid points are required for rigid fitting")
    x = source.astype(np.float32)
    y = x + flow.astype(np.float32)
    a = x - x.mean(axis=0)
    b = y - y.mean(axis=0)
    u, _, vh = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    return float(np.linalg.norm(a @ (u @ vh) - b, axis=1).mean())


def build_pairs(root, dataset):
    dd = dataset == "deepdeform"
    files = sorted((root / "data").glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No scenes under {root / 'data'}")
    threshold = 0.05 if dd else 0.10
    rows = []
    for path in tqdm(files, unit="scene", mininterval=4):
        with np.load(path, allow_pickle=dd) as data:
            pcs, flows = data["pcs"], data["flows"]
            masks = data["flow_masks"] if dd else None
        for i, j in combinations(range(len(pcs)), 2):
            flow = flows[i, j]
            if flow is None:
                continue
            mask = masks[i, j] if dd else None
            distance = mean_residual(pcs[i], flow, mask)
            if not np.isfinite(distance):
                raise ValueError(f"Invalid residual in {path}, frames {i} and {j}")
            if distance > threshold:
                rows.append((int(path.stem), i, j))
    if not rows:
        raise ValueError("No pairs satisfied the threshold")
    return np.asarray(rows, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cape", "deepdeform"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, help="Optional new list path for comparison")
    parser.epilog = "Use only trusted MPC-DD scene files. They may contain pickled arrays."
    args = parser.parse_args()
    root = args.data_root / "nonrigid" / ("mpc-cape" if args.dataset == "cape" else "mpc-dd")
    output = args.output or root / "reg_pairs.npy"
    if output.exists():
        parser.error(f"Refusing to overwrite {output}. Choose a new path with --output.")
    rows = build_pairs(root, args.dataset)
    with output.open("xb") as stream:
        np.save(stream, rows, allow_pickle=False)
    print(f"Wrote {len(rows)} candidate pairs to {output}")


if __name__ == "__main__":
    main()
