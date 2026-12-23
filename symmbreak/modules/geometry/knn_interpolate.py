# Adapted from Vision3D (MIT), copyright 2023 Zheng Qin.
from typing import Optional

import torch
from torch import Tensor

from symmbreak.modules.geometry.index_select import index_select
from symmbreak.modules.geometry.knn import keops_knn


def knn_interpolate(
    q_points: Tensor,
    s_points: Tensor,
    s_feats: Tensor,
    k: int = 3,
    eps: float = 1e-10,
    distance_limit: Optional[float] = None,
):
    """kNN interpolate.

    Args:
        q_points (Tensor): a Tensor of the query points in the shape of (M, 3).
        s_points (Tensor): a Tensor of the support points in the shape of (N, 3).
        s_feats (Tensor): a Tensor of the support features in the shape of (N, C).
        k (int): the number of the neighbors. Default: 3.
        eps (float): the safe number for division. Default: 1e-10.
        distance_limit (float, optional): the distance limit for the neighbors. If not None, the neighbors further than
            this distance are ignored.

    Returns:
        A Tensor of the features of the query points in the shape of (M, C).
    """
    knn_distances, knn_indices = keops_knn(q_points, s_points, k)  # (M, K)
    if distance_limit is not None:
        masks = torch.gt(knn_distances, distance_limit)  # (M, K)
        knn_distances.masked_fill_(masks, 1e10)
    weights = 1.0 / (knn_distances + eps)  # (M, K)
    weights = weights / weights.sum(dim=1, keepdims=True)  # (M, K)
    knn_feats = index_select(s_feats, knn_indices, dim=0)  # (M, K, C)
    q_feats = (knn_feats * weights.unsqueeze(-1)).sum(dim=1)  # (M, C)
    return q_feats
