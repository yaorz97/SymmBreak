# Third-party code and data

This distribution retains the research model's layer names so that its original checkpoint loads strictly. The following components informed the implementation or supplied adapted code.

| Source | Use in this repository | Notice |
| --- | --- | --- |
| [PARE-Net](https://github.com/yaorz97/PARENet) | Equivariant backbone, model structure and neighborhood conventions | Parent research project by Yao et al. |
| [GeoTransformer](https://github.com/qinzheng93/GeoTransformer) and [GraphSCNet](https://github.com/qinzheng93/GraphSCNet) | Geometric embedding, attention, matching and registration utilities | [MIT](licenses/GeoTransformer-GraphSCNet.txt) |
| [Vision3D](https://github.com/qinzheng93/vision3d) | Geometry operators, node sampling, deformation and the Gauss-Newton solver | [MIT](licenses/Vision3D.txt) |
| [Vector Neurons](https://github.com/FlyingGiraffe/vnn) | Vector layers and canonical frame construction | [MIT](licenses/VectorNeurons.txt) |
| [Lepard](https://github.com/rabbityl/lepard) | 3D rotary position encoding | [MIT](licenses/Lepard.txt) |
| [PAConv PointOps](https://github.com/CVMI-Lab/PAConv/tree/main/scene_seg/lib/pointops) | Heap-based CUDA nearest-neighbor query adapted through PARE-Net. The binding, input checks, stream handling and CUDA error reporting have changed. | [Apache-2.0](licenses/PAConv.txt) |

The weighted rigid fitting routine in [procrustes.py](symmbreak/modules/ops/procrustes.py) retains the original attribution to [PointDSC](https://github.com/XuyangBai/PointDSC). The grid follows the minimum-corner convention in PARE-Net, whose point utilities credit [KPConv](https://github.com/HuguesTHOMAS/KPConv-PyTorch).

The checkpoint, datasets and third-party software have separate terms. See [Data preparation](docs/DATA.md) for dataset access. No raw scans, body models, external repositories or precompiled CUDA objects are included in the source archive.
