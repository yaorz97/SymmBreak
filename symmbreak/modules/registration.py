"""Equivariant feature guided initialization and embedded deformation."""

import torch
from torch_scatter import scatter_max

from .geometry.embedded_deformation import apply_deformation
from .geometry.knn import knn
from .geometry.se3 import apply_transform
from .graph import anchors, graph_edges
from .icp import NonRigidICP
from .ops.distance import pairwise_distance
from .ops.procrustes import solve_local_rotations, weighted_procrustes


def correspondences(scores, ref_idx, src_idx):
    """Keep one occurrence of each (source, target) point pair across patches."""
    keep = scores > 0.015
    count = int(keep.sum())
    if count < 1000 or count > 20000:
        k = min(scores.numel(), max(1000, min(20000, count)))
        keep.zero_()
        keep.view(-1)[scores.flatten().topk(k).indices] = True
    b, r, s = keep.nonzero(as_tuple=True)
    pairs = torch.stack([src_idx[b, s], ref_idx[b, r]], dim=1)
    unique, inverse = pairs.unique(dim=0, return_inverse=True)
    last = scatter_max(torch.arange(len(pairs), device=pairs.device), inverse)[0]
    return unique[:, 0], unique[:, 1], scores[b[last], r[last], s[last]]


def best_hypotheses(inliers, nearest, node_count, stable_ties=False):
    """Use the original CUDA reduction by default, or a unique integer ranking for ties."""
    rates = inliers.float().mean(dim=1)
    if not stable_ties:
        return scatter_max(rates, nearest, dim_size=node_count)
    n = len(rates)
    # All hypotheses have the same number of neighbors. One extra inlier always
    # outranks the entire index term, which favors the earliest match on ties.
    rank = inliers.sum(dim=1) * n + torch.arange(n, 0, -1, device=inliers.device)
    _, best = scatter_max(rank, nearest, dim_size=node_count)
    # torch-scatter returns the source size for groups without any observations.
    return torch.cat([rates, rates.new_zeros(1)])[best], best


def initialize(nodes, ref, src, ref_vectors, src_vectors, scores, node_search, stable_ties):
    """Verify local poses on nearby matches and propagate them to graph nodes."""
    n = len(src)
    if n < 3:
        return None
    # Preserve the original patch gather layout for nearly rank-deficient SVDs.
    rotations = solve_local_rotations(src_vectors.contiguous(), ref_vectors.contiguous())
    poses = torch.eye(4, device=src.device).repeat(n, 1, 1)
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = ref - torch.einsum("bmn,bn->bm", rotations, src)
    k = max(2, int(n * 0.05))
    # Bound peak memory by evaluating the same local hypotheses in blocks.
    indices, inliers = [], []
    for start in range(0, n, 2048):
        sl = slice(start, start + 2048)
        dist = pairwise_distance(src[sl], src)
        ids = dist.topk(k, dim=-1, largest=False).indices
        predicted = apply_transform(src[ids], poses[sl])
        indices.append(ids)
        inliers.append(torch.linalg.norm(ref[ids] - predicted, dim=2) < 0.04)
    indices = torch.cat(indices)
    inliers = torch.cat(inliers)
    # Keep the two research implementations' nearest-node tie handling.
    if node_search == "keops":
        nearest = knn(src, nodes, 1).flatten()
    else:
        nearest = pairwise_distance(src, nodes).min(dim=1).indices
    rate, best = best_hypotheses(inliers, nearest, len(nodes), stable_ties)
    valid = rate > 0.10
    if not valid.any():
        # No verified local pose. Let ICP start at the identity.
        return None
    winners = best[valid]
    patch = indices[winners]
    weights = scores[patch] * inliers[winners]
    local = weighted_procrustes(src[patch], ref[patch], weights=weights, return_transform=True)
    closest = knn(nodes, nodes[valid], 1).flatten()
    pose = local[closest]
    pose[:, :3, 3] = (
        pose[:, :3, 3] - nodes + torch.einsum("bk,bkm->bm", nodes, pose[:, :3, :3].transpose(1, 2))
    )
    return pose


def register(
    ref_f, src_f, rv, sv, ref_idx, src_idx, scores, nodes, source, node_search, stable_ties
):
    src_i, ref_i, confidence = correspondences(scores, ref_idx, src_idx)
    src, ref = src_f[src_i], ref_f[ref_i]
    if not len(src):
        raise ValueError("The matcher found no correspondences")
    init = initialize(nodes, ref, src, rv[ref_i], sv[src_i], confidence, node_search, stable_ties)
    corr_ids, weights = anchors(src, nodes)
    full_ids, full_weights = anchors(source, nodes)
    edges = graph_edges(len(nodes), full_ids)
    solver = NonRigidICP(corr_lambda=5.0, arap_lambda=1.0, lm_lambda=0.01, num_iterations=1)
    poses = solver(nodes, src, ref, corr_ids, weights, edges, init_transforms=init)
    warped = apply_deformation(source, nodes, poses, full_ids, full_weights)
    return dict(
        warped_src_points=warped,
        src_corr_points=src,
        ref_corr_points=ref,
        corr_scores=confidence,
        identity_init=init is None,
    )
