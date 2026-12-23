# Adapted from Vision3D (MIT), copyright 2023 Zheng Qin.
from typing import Tuple

from pykeops.torch import LazyTensor
from torch import Tensor


def keops_knn(q_points: Tensor, s_points: Tensor, k: int) -> Tuple[Tensor, Tensor]:
    """kNN with PyKeOps.

    Args:
        q_points (Tensor): (*, N, C)
        s_points (Tensor): (*, M, C)
        k (int)

    Returns:
        knn_distance (Tensor): (*, N, k)
        knn_indices (LongTensor): (*, N, k)
    """
    num_batch_dims = q_points.dim() - 2
    xi = LazyTensor(q_points.unsqueeze(-2))  # (*, N, 1, C)
    xj = LazyTensor(s_points.unsqueeze(-3))  # (*, 1, M, C)
    dij = (xi - xj).norm2()  # (*, N, M)
    knn_distances, knn_indices = dij.Kmin_argKmin(k, dim=num_batch_dims + 1)  # (*, N, K)
    return knn_distances, knn_indices


def knn(q_points: Tensor, s_points: Tensor, k: int, return_distance=False):
    """Return in-bounds nearest neighbors, optionally with Euclidean distances."""
    k = min(k, s_points.shape[-2])
    distances, indices = keops_knn(q_points.contiguous(), s_points.contiguous(), k)
    indices = indices.contiguous()
    if return_distance:
        return distances.contiguous(), indices
    return indices
