"""Dual-normalized superpoint matching used before and after pose alignment."""

import torch
import torch.nn.functional as F

from symmbreak.modules.ops.distance import pairwise_distance


def match_nodes(ref, src, ref_mask, src_mask, *, adaptive):
    ref_ids = ref_mask.nonzero(as_tuple=True)[0]
    src_ids = src_mask.nonzero(as_tuple=True)[0]
    ref = F.normalize(ref[ref_ids], dim=-1)
    src = F.normalize(src[src_ids], dim=-1)
    scores = torch.exp(-pairwise_distance(ref, src, normalized=True))
    scores = (scores / scores.sum(dim=1, keepdim=True)) * (scores / scores.sum(dim=0, keepdim=True))
    if adaptive:
        keep = scores * scores.numel() > 20
        r, s = torch.where(keep)
        if len(r) >= 10:
            return ref_ids[r], src_ids[s], scores[keep]

    # The first alignment and sparse high-confidence cases both use the top 256.
    values, idx = scores.flatten().topk(min(256, scores.numel()))
    return ref_ids[idx // scores.shape[1]], src_ids[idx % scores.shape[1]], values
