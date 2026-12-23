"""Register an unlabeled pair of point clouds and export predictions as NPZ."""

import argparse
from pathlib import Path

import numpy as np

from .config import default_snapshot


def main(cfg=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if cfg is None:
        parser.add_argument("source", type=Path, help="N x 3 float array in metres (.npy)")
        parser.add_argument("target", type=Path, help="M x 3 float array in metres (.npy)")
    else:
        parser.add_argument("--src_file", dest="source", type=Path, help="Source .npy in metres")
        parser.add_argument("--ref_file", dest="target", type=Path, help="Target .npy in metres")
        parser.add_argument(
            "--data-root",
            type=Path,
            default=cfg.dataset_root,
            help="Use the first 4DMatch pair here when no input files are supplied",
        )
    parser.add_argument(
        "--checkpoint",
        "--weights",
        "--snapshot",
        type=Path,
        default=cfg.snapshot if cfg else default_snapshot(Path.cwd()),
    )
    parser.add_argument("--output", type=Path, default=Path("registration.npz"))
    parser.add_argument(
        "--stable-ties",
        action="store_true",
        help="Prefer the earliest correspondence when graph hypotheses tie",
    )
    args = parser.parse_args()
    if (args.source is None) != (args.target is None):
        parser.error("Provide both --src_file and --ref_file, or omit both for the 4DMatch demo.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint: {args.checkpoint}. Supply --weights PATH.")
    import torch

    if not torch.cuda.is_available():
        parser.error("Use CUDA-enabled PyTorch on an NVIDIA GPU")
    from symmbreak.datasets.preprocess import prepare_inputs, pyramid
    from symmbreak.model import load_model

    if args.source is None:
        from symmbreak.datasets import Benchmark

        example = Benchmark(args.data_root, "4dmatch")[0]
        print(f"Using 4DMatch pair {example.key}")
        source, target = example.source, example.target
    else:
        source = np.load(args.source, allow_pickle=False)
        target = np.load(args.target, allow_pickle=False)
    model = load_model(args.checkpoint, stable_ties=args.stable_ties)
    result = model(prepare_inputs(*pyramid(source, target)))
    arrays = {
        key: value.cpu().numpy() if torch.is_tensor(value) else value
        for key, value in result.items()
    }
    if not np.isfinite(arrays["warped_src_points"]).all():
        raise ValueError("Registration produced non-finite coordinates")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, source=source, target=target, **arrays)
    print(
        f"Saved {len(source)} warped points and {len(arrays['corr_scores'])} matches to {args.output}"
    )
