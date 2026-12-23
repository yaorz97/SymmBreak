"""Validate per-pair scores and report benchmark means at the end of testing."""

import csv
import hashlib
import math

from .metrics import METRICS


def aggregate(folder, metadata):
    """Check a split's ordered pair IDs before averaging the four metrics."""
    start = metadata.get("start_index", 0)
    count = metadata["pairs"]
    if start < 0 or count <= 0 or start + count > metadata.get("available", start + count):
        raise ValueError(f"Invalid pair range in {folder}")

    totals = dict.fromkeys(METRICS, 0.0)
    digest = hashlib.sha256()
    seen = set()
    fallbacks = 0
    with (folder / "pairs.csv").open(encoding="utf8", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"index", "pair", "identity_init", *METRICS}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(f"Missing columns in {folder / 'pairs.csv'}")
        for expected, row in enumerate(rows, start):
            key = row["pair"]
            if row["index"] != str(expected) or not key or key in seen:
                raise ValueError(f"Missing, duplicate or out-of-order pair at index {expected}")
            if row["identity_init"] not in ("True", "False"):
                raise ValueError(f"Invalid identity_init at {key}")
            seen.add(key)
            digest.update((key + "\n").encode())
            fallbacks += row["identity_init"] == "True"
            for metric in METRICS:
                value = float(row[metric] or "nan")
                if not math.isfinite(value) or value < 0 or (metric != "EPE" and value > 1):
                    raise ValueError(f"Invalid {metric} at {key}")
                totals[metric] += value

    if len(seen) != count:
        raise ValueError(f"Expected {count} pairs in {folder}, found {len(seen)}")
    if digest.hexdigest() != metadata["pair_ids_sha256"]:
        raise ValueError(f"Pair IDs differ from the recorded selection in {folder}")
    means = {key: value / count for key, value in totals.items()}
    return dict(metadata, identity_initializations=fallbacks, metrics=means)


def report(summary):
    name = summary["dataset"]
    count = summary["pairs"]
    available = summary.get("available", count)
    scope = f"{count}/{available} pairs, partial" if count < available else f"{count} pairs"
    means = summary["metrics"]
    print(
        f"{name} ({scope})  EPE {means['EPE']:.5f} m  AccS {100 * means['AccS']:.2f}%  "
        f"AccR {100 * means['AccR']:.2f}%  OR {100 * means['OR']:.2f}%",
        flush=True,
    )
    if name != "deepdeform" and available != summary["paper_count"]:
        print(
            f"Selection has {available} available pairs. The paper reports {summary['paper_count']}."
        )
