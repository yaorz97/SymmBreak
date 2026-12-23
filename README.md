<h2 align="center">SymmBreak: Resolving Symmetric Ambiguities in Non-Rigid Registration by Orientation-Guided Feature Matching</h2>

<p align="center">
  <a href="https://scholar.google.com/citations?user=udCF7q4AAAAJ">Runzhao Yao</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=r2bk4sQAAAAJ">Shaoyi Du</a><sup>2,*</sup>,
  Zhenjie Zhao<sup>1</sup>, Runhua Wang<sup>1</sup>, Xuebo Zhang<sup>1</sup>
</p>
<p align="center">
  <sup>1</sup>Nankai University, China &nbsp; · &nbsp; <sup>2</sup>Xi'an Jiaotong University, China<br>
  <sup>*</sup>Corresponding author
</p>
<p align="center">
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#todo">TODO</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#datasets">Datasets &amp; model</a> ·
  <a href="#demo">Demo</a> ·
  <a href="#testing">Testing</a> ·
  <a href="#citation">Citation</a>
</p>

## Introduction

**SymmBreak** is an orientation-guided framework for non-rigid point cloud registration. It aligns deformable shapes with or without symmetric parts.

Symmetry makes feature matching ambiguous. In two scans of a moving person, for example, a pose-agnostic matcher can pair one hand with the opposite hand because their local geometry is so similar. Our key observation is that **geometrically similar regions can differ in orientation**. SymmBreak uses these directional cues to decide which points correspond across scans.

<p align="center">
  <img src="assets/teaser.png" width="850" alt="GeoTrans and SymmBreak matches on a human scan, shown from the side and above with endpoint error maps"><br>
  <em>The top view reveals crossed correspondences in the GeoTrans prediction. SymmBreak matches the same body parts across poses.</em>
</p>

## Method

We address mirror symmetry and rotational symmetry in two stages.

1. **Chirality-aware feature embedding.** Rotating a hand changes its pose but preserves its handedness. Our embedding is invariant to rotation and sensitive to reflection, so the matcher can distinguish a local patch from its mirror image.
2. **Orientation-Guided Transformer.** A nearly cylindrical region of an arm can look the same after rotation about its axis. This rotational symmetry makes it difficult to find a unique match from local geometry alone. The transformer relates the patch to more distinctive regions, using both their spatial arrangement and relative orientations to guide the match.

A local transformer then combines features at multiple scales to find dense point correspondences within matched patches. These correspondences initialize a deformation graph, which non-rigid ICP refines to align the source cloud with the target.

<p align="center">
  <img src="assets/framework.png" width="920" alt="SymmBreak pipeline showing chirality-aware feature extraction, orientation-guided sparse matching, dense patch matching and non-rigid refinement">
</p>

## Results

We evaluate one model trained on **4DMatch**. The **4DLoMatch** split tests registration under low overlap. **CAPE** and **DeepDeform** test how well the model transfers to new datasets. The outlier ratio (OR) is the fraction of source points whose relative displacement error exceeds 30%.

- On **4DLoMatch**, SymmBreak reduces OR from 17.5% with GraphSCNet + Lepard to 8.9%, a **49.1% relative reduction**.
- On **CAPE**, the 4DMatch-trained model reduces OR from 50.1% with GraphSCNet + GeoTransformer to 37.7%, a **24.8% relative reduction**.

Tables II and IV of the paper report the following results. See the [evaluation protocol](docs/EVALUATION.md#metrics-and-aggregation) for the definitions of endpoint error (EPE), strict accuracy (AccS) and relaxed accuracy (AccR).

| Benchmark | Pairs | EPE (m) ↓ | AccS (%) ↑ | AccR (%) ↑ | OR (%) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4DMatch](experiments/4DMatch) | 2,590 | 0.030 | 77.0 | 90.1 | 6.1 |
| [4DLoMatch](experiments/4DMatch) | 1,175 | 0.063 | 52.2 | 75.1 | 8.9 |
| [CAPE](experiments/CAPE) | 11,288 | 0.061 | 60.6 | 79.9 | 37.7 |
| [DeepDeform](experiments/DeepDeform) | 1,011 | 0.111 | 30.1 | 53.2 | 51.0 |

> **Reproducing the results**
>
> The DeepDeform evaluator reads every pair in the local manifest. The reference archive contains 1,017 pairs, while Table IV reports 1,011. The available [checkpoint](docs/EVALUATION.md#checkpoint) records epoch 50, while Table I lists 40 training epochs. Include the pair count and checkpoint in any comparison.

## TODO

- [x] Provide inference and evaluation scripts for 4DMatch, 4DLoMatch, CAPE and DeepDeform.
- [ ] **Open-source the training code.** We are organizing the training code and will release it in this repository alongside the evaluation scripts.

<a id="installation"></a>

## 🔧 Installation

This repository provides **inference and evaluation**. All three datasets use the same checkpoint.

We tested the code on Linux x86-64 with Python 3.8, PyTorch 1.13.0 (CUDA 11.6), the CUDA 11.8 toolkit and an NVIDIA GeForce RTX 4090. Start in the repository root with a C++ compiler, a compatible NVIDIA driver and `nvcc` on your `PATH`.

```bash
conda create -n symmbreak python=3.8 pip -y
conda activate symmbreak
python -m pip install "setuptools==75.3.0" "wheel==0.45.1"
python -m pip install torch==1.13.0+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install --no-index --only-binary=:all: torch-scatter==2.1.1 \
    -f https://data.pyg.org/whl/torch-1.13.0+cu116.html
python -m pip install -r requirements.txt

export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
# RTX 4090 with PyTorch 1.13 only. On other GPUs, let PyTorch infer the architecture.
export TORCH_CUDA_ARCH_LIST="8.6+PTX"
MAX_JOBS=2 python setup.py build_ext --inplace
python -m unittest discover -s tests -v
```

The build compiles the voxel sampler, graph-node sampler and CUDA nearest-neighbor search. PyKeOps compiles additional kernels on first use.

<a id="datasets"></a>

## 💾 Datasets and pre-trained model

For your own point clouds, you only need the model. For benchmark evaluation, download the splits you plan to use.

| Resource | Preparation |
| --- | --- |
| Pre-trained model | Place the separately distributed checkpoint in [pretrain/](pretrain/README.md) as `symmbreak.pth.tar`. Verify its [SHA-256](docs/EVALUATION.md#checkpoint) before loading. |
| 4DMatch and 4DLoMatch | Download the filtered splits from [DeformationPyramid](https://github.com/rabbityl/DeformationPyramid#obtain-the-4dmatch-benchmark). |
| CAPE and DeepDeform | Obtain MPC-CAPE and MPC-DD from [SyNoRiM](https://github.com/huangjh-pub/synorim/tree/merged/pytorch#dataset). Follow the [data guide](docs/DATA.md#pair-lists) to prepare the pair lists. |

The scripts expect the following layout by default.

```text
SymmBreak/
├── pretrain/symmbreak.pth.tar
└── datasets/
    ├── 4DMatch/
    │   ├── 4DMatch-F/<sequence>/<pair>.npz
    │   └── 4DLoMatch-F/<sequence>/<pair>.npz
    └── nonrigid/
        ├── mpc-cape/       # data/*.npz and reg_pairs.npy
        └── mpc-dd/         # data/*.npz and reg_pairs.npy
```

To keep your data elsewhere, pass `--data-root /path/to/datasets` or edit `dataset_root` in the experiment's `config.py`. The data root is the parent of `4DMatch/` and `nonrigid/`. Explicit paths are relative to your current directory.

<a id="demo"></a>

## ⚽ Demo

From the repository root, run the demo on the first 4DMatch test pair. It writes `registration.npz` in the experiment directory.

```bash
cd experiments/4DMatch
python demo.py
```

To register your own scans from the same directory, supply two NumPy arrays of 3D coordinates in metres. The clouds may have different numbers of points. The model expects dense scans at scales comparable to the benchmarks.

```bash
python demo.py --src_file source.npy --ref_file target.npy \
    --weights ../../pretrain/symmbreak.pth.tar --output my_pair.npz
```

The archive contains the input clouds, the warped source in the target frame, matched points, confidence scores and the initial rigid transform. To recover the displacement of each source point, subtract its original coordinates from its warped coordinates.

```python
import numpy as np

with np.load("my_pair.npz") as result:
    flow = result["warped_src_points"] - result["source"]
```

You can also run `python infer.py source.npy target.npy` from the repository root.

<a id="testing"></a>

## ⛳ Testing

Start each block from the repository root. Each `test.py` command runs inference, saves per-pair scores and prints the final EPE, AccS, AccR and OR. Add `--max-samples 5` for a quick check.

### 4DMatch and 4DLoMatch

```bash
cd experiments/4DMatch
python test.py --benchmark 4DMatch
python test.py --benchmark 4DLoMatch
```

### CAPE

```bash
cd experiments/CAPE
python test.py
```

### DeepDeform

Use **trusted MPC-DD archives only**. Legacy scene files contain pickled NumPy arrays, which the loader reads automatically. Unpickling untrusted data can execute code.

```bash
cd experiments/DeepDeform
python test.py
```

By default, the test covers every row of `mpc-dd/reg_pairs.npy` in order. See the [DeepDeform evaluation protocol](docs/DATA.md#deepdeform-evaluation-protocol).

### All benchmarks

```bash
# Check the manifests and load one example per split without a GPU.
python evaluate.py --dataset all --check-data

# Run all four evaluations on a GPU.
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset all --output results/full
```

### Inspecting results

Each run creates a new directory. The experiment scripts use `output/<experiment>/<timestamp>/`, and `evaluate.py` uses `results/<timestamp>/`. Each split contains a `pairs.csv` and a `summary.json`. The final scores give each pair equal weight.

Pass `--snapshot PATH` to select a different checkpoint or `--output PATH` to choose a new run directory. See [output files](docs/EVALUATION.md#output-files) for the full layout and optional point cloud exports.

## Code layout

| Path | Contents |
| --- | --- |
| [experiments/](experiments) | Dataset-specific configurations, test scripts and the 4DMatch demo |
| [symmbreak/datasets/](symmbreak/datasets) | Benchmark readers and point cloud preprocessing |
| [symmbreak/engine/](symmbreak/engine) | Shared test loop, evaluation metrics and demo |
| [symmbreak/model.py](symmbreak/model.py) and [modules/](symmbreak/modules) | Shared model, equivariant backbone, transformers and registration |
| [symmbreak/extensions/](symmbreak/extensions) | C++ and CUDA operators |
| [tools/](tools) | MPC pair-list generation |

## Citation

If you use SymmBreak in your research, please cite the paper.

```bibtex
@misc{yao_symmbreak,
  title  = {{SymmBreak}: Resolving Symmetric Ambiguities in Non-Rigid Registration by Orientation-Guided Feature Matching},
  author = {Yao, Runzhao and Du, Shaoyi and Zhao, Zhenjie and Wang, Runhua and Zhang, Xuebo}
}
```

## Acknowledgements

We build on [PARE-Net](https://github.com/yaorz97/PARENet) and thank the authors of [GeoTransformer](https://github.com/qinzheng93/GeoTransformer), [GraphSCNet](https://github.com/qinzheng93/GraphSCNet), [Vision3D](https://github.com/qinzheng93/vision3d), [Vector Neurons](https://github.com/FlyingGiraffe/vnn), [Lepard](https://github.com/rabbityl/lepard) and [PAConv](https://github.com/CVMI-Lab/PAConv) for sharing their code.

## License

Original SymmBreak code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY.md) for retained licenses. Model weights and datasets are subject to their own terms.
