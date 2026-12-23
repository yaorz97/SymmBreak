"""Evaluate SymmBreak on one benchmark or the entire suite."""

import argparse
import csv
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

from symmbreak.datasets import PAPER_COUNTS, SPLITS, Benchmark

from .config import default_snapshot
from .evaluator import aggregate, report
from .metrics import METRICS, score_pair


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(cfg):
    parser = argparse.ArgumentParser(description=__doc__)
    if cfg is None or "DeepDeform" in cfg.benchmarks:
        parser.epilog = "Use only trusted MPC-DD scene files. They may contain pickled arrays."
    if cfg:
        cfg.add_benchmark(parser)
    else:
        parser.add_argument(
            "--dataset", dest="benchmark", type=str.lower, choices=[*SPLITS, "all"], default="all"
        )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=cfg.dataset_root if cfg else Path("datasets"),
        help="Parent of 4DMatch/ and nonrigid/",
    )
    parser.add_argument(
        "--snapshot",
        "--checkpoint",
        dest="checkpoint",
        type=Path,
        default=cfg.snapshot if cfg else default_snapshot(Path.cwd()),
        help="Trusted SymmBreak model file",
    )
    parser.add_argument(
        "--output", type=Path, help="New run directory (default: timestamped subdirectory)"
    )
    parser.add_argument("--max-samples", type=positive, help="Evaluate up to N pairs per split")
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Check paths, manifests and one sample per split without a GPU",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Also save point coordinates, poses and scores as NPZ",
    )
    parser.add_argument(
        "--start-index", type=int, default=0, help="Zero-based start within each selected split"
    )
    parser.add_argument("--seed", type=int, default=cfg.seed if cfg else 7351)
    parser.add_argument(
        "--stable-ties",
        action="store_true",
        help="Prefer the earliest correspondence when graph hypotheses tie",
    )
    return parser.parse_args()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def evaluate(model, dataset, args, run):
    import torch

    from symmbreak.datasets.preprocess import prepare_inputs, pyramid

    name = dataset.name
    start = args.start_index
    count = min(len(dataset) - start, args.max_samples or len(dataset))
    folder = run / name
    folder.mkdir()
    if args.save_predictions:
        (folder / "predictions").mkdir()
    started = time.monotonic()
    keys = hashlib.sha256()
    fields = ["index", "pair", "points", "matches", "identity_init", *METRICS]
    with (folder / "pairs.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i in tqdm(range(start, start + count), desc=name, unit="pair", mininterval=5):
            try:
                pair = dataset[i]
                inputs = prepare_inputs(*pyramid(pair.source, pair.target))
                output = model(inputs, node_search="torch" if dataset.is_4d else "keops")
                warped = output["warped_src_points"]
                source = inputs["points"][0][inputs["ref_lengths"][0] :]
                metrics = score_pair(
                    source,
                    warped,
                    torch.from_numpy(pair.flow).cuda(),
                    torch.from_numpy(pair.transform).cuda(),
                )
                if args.save_predictions:
                    arrays = {k: v.cpu().numpy() for k, v in output.items() if torch.is_tensor(v)}
                    np.savez_compressed(
                        folder / "predictions" / f"{i:06}.npz",
                        source=pair.source,
                        target=pair.target,
                        **arrays,
                    )
                row = dict(
                    index=i,
                    pair=pair.key,
                    points=len(source),
                    matches=len(output["corr_scores"]),
                    identity_init=output["identity_init"],
                    **metrics,
                )
                writer.writerow(row)
                keys.update((dataset.key(i) + "\n").encode())
            except Exception as exc:
                raise RuntimeError(f"{name} pair {i} ({dataset.key(i)}) failed: {exc}") from exc
    summary = dict(
        dataset=name,
        protocol=dataset.protocol,
        start_index=start,
        pairs=count,
        available=len(dataset),
        paper_count=PAPER_COUNTS[name],
        partial=count < len(dataset),
        pair_ids_sha256=keys.hexdigest(),
        seconds=round(time.monotonic() - started, 2),
        units={"EPE": "m", "AccS": "fraction", "AccR": "fraction", "OR": "fraction"},
    )
    summary = aggregate(folder, summary)
    write_json(folder / "summary.json", summary)
    report(summary)
    return summary


def main(cfg=None):
    args = parse_args(cfg)
    names = list(SPLITS) if args.benchmark == "all" else [args.benchmark]
    datasets = []
    for name in names:
        data = Benchmark(args.data_root, name)
        if not 0 <= args.start_index < len(data):
            raise ValueError(f"Invalid --start-index for {name} with {len(data)} pairs")
        first = data[args.start_index]
        print(f"{name} | {data.protocol} | {len(data)} pairs | first {first.key}", flush=True)
        if name != "deepdeform" and len(data) != PAPER_COUNTS[name]:
            print(
                f"WARNING: {name} has {len(data)} pairs, paper reports {PAPER_COUNTS[name]}. "
                "Treat these as different evaluation sets.",
                flush=True,
            )
        datasets.append(data)
    if args.check_data:
        return
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Pass --snapshot with the weight file. Missing {args.checkpoint}")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Inference requires an NVIDIA GPU and CUDA-enabled PyTorch")
    from symmbreak.model import load_model

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_model(args.checkpoint, stable_ties=args.stable_ties)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    parent = cfg.output_dir if cfg else Path("results")
    run = args.output or parent / stamp
    run.mkdir(parents=True, exist_ok=False)
    print(f"Writing {run}", flush=True)
    meta = dict(
        seed=args.seed,
        stable_ties=args.stable_ties,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        start_index=args.start_index,
        max_samples=args.max_samples,
        splits=names,
        save_predictions=args.save_predictions,
    )
    write_json(run / "run.json", meta)
    results = {}
    for data in datasets:
        results[data.name] = evaluate(model, data, args, run)
    write_json(run / "summary.json", results)
