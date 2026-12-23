import math

import torch
import torch.nn as nn

from symmbreak.modules.layers.position import SinusoidalPositionalEmbedding
from symmbreak.modules.ops.distance import pairwise_distance


class GeometricStructureEmbedding(nn.Module):
    def __init__(self, hidden_dim, sigma_d, sigma_a, angle_k, reduction_a="max"):
        super(GeometricStructureEmbedding, self).__init__()
        self.sigma_d = sigma_d
        self.sigma_a = sigma_a
        self.factor_a = 180.0 / (self.sigma_a * math.pi)
        self.angle_k = angle_k

        self.embedding = SinusoidalPositionalEmbedding(hidden_dim)
        self.proj_d = nn.Linear(hidden_dim, hidden_dim)
        self.proj_a = nn.Linear(hidden_dim, hidden_dim)

        self.reduction_a = reduction_a
        if self.reduction_a not in ["max", "mean"]:
            raise ValueError(f"Unsupported reduction mode: {self.reduction_a}.")

    @torch.no_grad()
    def get_embedding_indices(self, points):
        r"""Compute the indices of pair-wise distance embedding and triplet-wise angular embedding.

        Args:
            points: torch.Tensor (B, N, 3), input point cloud

        Returns:
            d_indices: torch.FloatTensor (B, N, N), distance embedding indices
            a_indices: torch.FloatTensor (B, N, N, k), angular embedding indices
        """
        batch_size, num_point, _ = points.shape

        dist_map = torch.sqrt(pairwise_distance(points, points))  # (B, N, N)
        d_indices = dist_map / self.sigma_d

        k = self.angle_k
        knn_indices = dist_map.topk(k=k + 1, dim=2, largest=False)[1][:, :, 1:]  # (B, N, k)
        knn_indices = knn_indices.unsqueeze(3).expand(batch_size, num_point, k, 3)  # (B, N, k, 3)
        expanded_points = points.unsqueeze(1).expand(
            batch_size, num_point, num_point, 3
        )  # (B, N, N, 3)
        knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)  # (B, N, k, 3)
        ref_vectors = knn_points - points.unsqueeze(2)  # (B, N, k, 3)

        anc_vectors = points.unsqueeze(1) - points.unsqueeze(2)  # (B, N, N, 3)
        ref_vectors = ref_vectors.unsqueeze(2).expand(
            batch_size, num_point, num_point, k, 3
        )  # (B, N, N, k, 3)
        anc_vectors = anc_vectors.unsqueeze(3).expand(
            batch_size, num_point, num_point, k, 3
        )  # (B, N, N, k, 3)
        sin_values = torch.linalg.norm(
            torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1
        )  # (B, N, N, k)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)  # (B, N, N, k)
        angles = torch.atan2(sin_values, cos_values)  # (B, N, N, k)
        a_indices = angles * self.factor_a

        return d_indices, a_indices

    def forward(self, points):
        d_indices, a_indices = self.get_embedding_indices(points)

        d_embeddings = self.embedding(d_indices)
        d_embeddings = self.proj_d(d_embeddings)

        a_embeddings = self.embedding(a_indices)
        a_embeddings = self.proj_a(a_embeddings)

        if self.reduction_a == "max":
            a_embeddings = a_embeddings.max(dim=3)[0]
        else:
            a_embeddings = a_embeddings.mean(dim=3)
        embeddings = d_embeddings + a_embeddings

        return embeddings


class VolumetricPositionEncoding(nn.Module):
    """Rotary embeddings for (N, 3) superpoints and (B, N, 3) patches."""

    def __init__(self, feature_dim, voxel_size):
        super().__init__()
        if feature_dim % 6:
            raise ValueError("Need two channels per axis per frequency")
        self.voxel_size = voxel_size
        self.axis_dim = feature_dim // 3

    @torch.no_grad()
    def forward(self, xyz):
        frequency = torch.exp(
            torch.arange(0, self.axis_dim, 2, dtype=torch.float, device=xyz.device)
            * (-math.log(10000.0) / self.axis_dim)
        )
        angles = (xyz / self.voxel_size).unsqueeze(-1) * frequency
        angles = angles.flatten(-2).repeat_interleave(2, dim=-1)
        return torch.stack([angles.cos(), angles.sin()], dim=-1)
