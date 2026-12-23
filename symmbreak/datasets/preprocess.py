"""Build the reference-first point pyramid without any ground-truth labels."""

import torch

from symmbreak import _native


def pyramid(source, target, spacing=0.08):
    """CPU float32 arrays in metres. Order is source, target at the public API."""
    src, ref = [
        torch.as_tensor(p, dtype=torch.float32, device="cpu").contiguous() for p in (source, target)
    ]
    for points in (src, ref):
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 24
            or not points.isfinite().all()
        ):
            raise ValueError("Expected at least 24 finite 3D points per cloud")
    nodes = _native.sample_nodes(src, spacing)
    levels = [(ref, src)]
    for voxel in (0.02, 0.04, 0.08):
        levels.append(tuple(_native.grid_subsample(p, voxel) for p in levels[-1]))
    if min(map(len, levels[1])) < 24 or min(map(len, levels[-1])) < 4:
        raise ValueError("Insufficient occupied voxels. Check coordinate units (metres).")
    return levels, nodes


def prepare_inputs(levels, node_indices):
    """Construct disjoint neighborhoods on GPU. Only the encoder uses 35-NN."""
    levels = [tuple(p.cuda(non_blocking=True) for p in pair) for pair in levels]

    def query(i, j, k=35):
        ref, src = levels[i]
        support_ref, support_src = levels[j]
        return torch.cat(
            [
                _native.knn_indices(ref, support_ref, k),
                _native.knn_indices(src, support_src, k) + len(support_ref),
            ]
        )

    return dict(
        points=[torch.cat(pair) for pair in levels],
        ref_lengths=[len(pair[0]) for pair in levels],
        neighbors=[None] + [query(i, i) for i in range(1, 4)],
        subsampling=[query(i + 1, i) for i in range(3)],
        upsampling=[query(i, i + 1, 1) for i in (1, 2)],
        node_indices=node_indices.cuda(non_blocking=True),
    )
