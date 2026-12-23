# Evaluation protocol

## Checkpoint

Use the same 4DMatch-trained model for all datasets. The reference snapshot records epoch 50 and 581,350 iterations. It contains 361 state entries. The network has 6,339,785 trainable parameters. The paper's training table lists 40 epochs. The archive contains an epoch-50 snapshot, so these results should be attributed to that checkpoint.

```text
1b589efb90e7363879cd0498c308249178d5eed3cc2468bf68b92d7558d611be  pretrain/symmbreak.pth.tar
```

Check with `sha256sum pretrain/symmbreak.pth.tar`. Only load weights from trusted sources. The loader uses `weights_only=True`, translates the historical transformer embedding prefix and requires an exact state-dict match.

## What enters the model

The input pyramid contains only coordinates, lengths, neighborhoods and graph node indices. The backbone uses three subsampled levels with 2, 4 and 8 cm voxel widths. The coarse matcher estimates an initial rigid pose. The orientation-guided transformer refines the matches, and a local transformer scores point pairs inside 24-point patches. The final stage verifies local rigid hypotheses and applies one Gauss-Newton step on the graph. Reference and source points occupy disjoint neighborhoods.

The point reader keeps the labels separate from this input. The evaluation code applies the ground-truth flow before the supplied rigid transform. For MPC-CAPE and MPC-DD the transform is the identity.

## Metrics and aggregation

For each source point, let `u` be its ground-truth total displacement and `v` the predicted displacement. Set `e = ||v - u||₂` and `r = e / (||u||₂ + 1e-20)`.

| Key | Per-pair definition | Preferred direction |
| --- | --- | --- |
| EPE | Mean of e in metres | Lower |
| AccS | Fraction with e < 0.025 m or r < 0.025 | Higher |
| AccR | Fraction with e < 0.05 m or r < 0.05 | Higher |
| OR | Fraction with r > 0.30 | Lower |

Every source point contributes, including non-overlap regions. Each pair gets equal weight in the final mean, irrespective of cloud size. CSV and JSON values for AccS, AccR and OR are fractions. The terminal displays percentages.

## Repeating an experiment

- The default seed is 7351. Data order is fixed. Evaluation uses one pair at a time and requires no calibration set.
- The original 4DMatch implementation assigns matches to nodes by a squared-distance matrix. The MPC implementation uses PyKeOps nearest neighbors. The evaluator preserves these choices.
- The default GPU reduction may choose different correspondences when verification scores tie. Add `--stable-ties` to prefer the first match in each tie. Record this setting alongside results. GPU accumulation order and floating-point differences can still affect the last digits.
- If no local pose passes verification, ICP starts from the identity. The CSV and summary count these cases. Malformed files or non-finite predictions stop the evaluation.
- For low CPU overhead when running multiple jobs, set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Set `CUDA_VISIBLE_DEVICES` before launching Python.
- Use `--start-index I --max-samples N` to evaluate a contiguous interval of one split. The index is zero-based in the ordered file list or pair manifest. Each run must use a distinct directory. When combining intervals, verify the pair IDs and take the mean across CSV rows. Unequal intervals require weighting by their sample counts.

## Running individual experiments

Each experiment has a `config.py` with a `make_cfg()` function. The configuration defines the available benchmarks, input root, snapshot path, seed and output directory. The root evaluator also accepts the original `--dataset` and `--checkpoint` flags. The default weight search order is `pretrain/symmbreak.pth.tar`, then `weights/symmbreak.pth.tar`.

For a short test, run the following command from the repository root.

```bash
python experiments/4DMatch/test.py --benchmark 4DLoMatch --start-index 2 --max-samples 5 --output results/short
```

The test script computes all four metrics while each prediction is in memory. It validates the saved rows, checks the ordered pair IDs and reports the mean scores when the split finishes. Each pair contributes equally. The example above saves the scores in `results/short/4dlomatch/summary.json`.

## Output files

`test.py` creates `output/<experiment>/<UTC timestamp>/` and `evaluate.py` creates `results/<UTC timestamp>/`. Use `--output PATH` to choose a new directory.

By default only scores and metadata are saved. Add `--save-predictions` to keep point clouds. Try `--max-samples 1` first to estimate disk use.

| Path | Contents |
| --- | --- |
| `run.json` | Seed, selection options, checkpoint SHA-256, framework versions and GPU |
| `summary.json` | Final per-split results for the requested run |
| `<split>/summary.json` | Pair count, protocol name, ordered pair-ID digest, units, elapsed time and mean metrics |
| `<split>/pairs.csv` | Pair ID, index, source point count, number of matches, initialization fallback and four metrics |
| `<split>/predictions/NNNNNN.npz` | Optional arrays with source, target, warped source, initial pose, paired points and confidences |

An interrupted run can leave a partial CSV. A split is complete only after its summary has been written. Check `partial` and `available` before citing a result.
