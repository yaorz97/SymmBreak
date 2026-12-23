"""Embedded deformation graph. Nodes are connected if a point uses both."""

import torch

from .geometry.knn import knn


def anchors(points, nodes, num_anchors=6, coverage=0.08):
    distances, indices = knn(points, nodes, num_anchors, return_distance=True)
    weights = torch.exp(-(distances**2) / (2.0 * coverage**2)).clamp(min=1e-6)
    return indices, weights / weights.sum(dim=1, keepdim=True)


def graph_edges(node_count, indices):
    membership = torch.zeros((node_count, len(indices)), device=indices.device)
    membership[indices, torch.arange(len(indices), device=indices.device)[:, None]] = 1.0
    adjacency = membership @ membership.T
    return (adjacency > 0).nonzero().contiguous()
