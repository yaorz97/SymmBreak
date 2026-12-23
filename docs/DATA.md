# Preparing evaluation data

All commands run from the repository root. Use `--data-root PATH` to point to the **parent** of `4DMatch` and `nonrigid`. Only the requested split needs to be present.

```text
datasets/
├── 4DMatch/
│   ├── 4DMatch-F/<sequence>/<pair>.npz
│   └── 4DLoMatch-F/<sequence>/<pair>.npz
└── nonrigid/
    ├── mpc-cape/
    │   ├── data/0000.npz ...
    │   └── reg_pairs.npy
    └── mpc-dd/
        ├── data/0000.npz ...
        └── reg_pairs.npy
```

## 4DMatch and 4DLoMatch

Obtain the filtered benchmark from [DeformationPyramid](https://github.com/rabbityl/DeformationPyramid#obtain-the-4dmatch-benchmark). Extract the two `-F` directories. No training split, cached correspondences or GeoTransformer weights are needed.

Each pair must contain `s_pc`, `t_pc`, `s2t_flow`, `rot` and `trans`. Coordinates and displacements are in metres. The ground-truth target of a row vector `p` is `(p + s2t_flow) @ rot.T + trans.reshape(3)`. Files are visited in lexicographic order within each split.

## CAPE and DeepDeform

Follow the [SyNoRiM dataset instructions](https://github.com/huangjh-pub/synorim/tree/merged/pytorch#dataset) and accept the applicable terms before obtaining **MPC-CAPE** and **MPC-DD**. These are the processed multi-frame point clouds. The original mesh and RGB-D datasets have different formats.

A scene file stores `pcs[frame]` and `flows[source, target]`. DeepDeform also supplies `flow_masks`. **Use MPC-DD scene files only from trusted sources.** The test scripts and pair-list generator automatically read legacy DeepDeform object arrays. Unpickling untrusted arrays can execute code. Pickle loading stays disabled for CAPE, 4DMatch, 4DLoMatch, custom clouds and all pair lists.

### Pair lists

Use the supplied `reg_pairs.npy` when available. Otherwise generate it from the numbered scenes. Each integer row is a zero-based triple `[sequence, source_frame, target_frame]`. The generator considers forward pairs, fits a proper rigid transformation to the source and its ground-truth deformation, and keeps pairs whose mean residual exceeds 10 cm for CAPE or 5 cm for DeepDeform. DeepDeform uses valid flow entries for this filtering step. The evaluation metrics use all source points, as in the research evaluator.

```bash
python tools/build_pairs.py --dataset cape --data-root datasets
python tools/build_pairs.py --dataset deepdeform --data-root datasets
```

The script refuses to overwrite an existing list. Use `--output candidates.npy` to generate a comparison file. Rebuilding both files from the reference archives reproduced their original contents byte for byte.

| List | Rows | SHA-256 of the reference NPY file |
| --- | ---: | --- |
| MPC-CAPE | 11,288 | `f831d5731b60e727af71af4c5926171ea43e2ff0f6ab089e77199e345e5eb2ff` |
| MPC-DD | 1,017 | `8414d32ddadbe07740be07842317af2858b79a80473d21baf5e42e82ff8fcd33` |

### DeepDeform evaluation protocol

Both `evaluate.py` and `experiments/DeepDeform/test.py` use every row in `mpc-dd/reg_pairs.npy` in file order by default. The manifest length determines the evaluation size. The reference manifest contains 1,017 pairs. Table IV reports 1,011 pairs. Report the actual pair count with your scores.

Use `--start-index` or `--max-samples` only when you want to evaluate a specific interval.

## Check the layout

```bash
python evaluate.py --dataset all --check-data
```

This checks the manifests, referenced sequence paths and one example per split. It does not run inference. To check one dataset, replace `all` with its CLI name. A full evaluation stops on malformed records and identifies the offending pair.
