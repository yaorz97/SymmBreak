import torch
import torch.nn as nn

from symmbreak.modules.geometry.se3 import apply_transform
from symmbreak.modules.layers.matching import match_nodes
from symmbreak.modules.ops.procrustes import WeightedProcrustes, solve_local_rotations


class CoarseRegistration(nn.Module):
    def __init__(self):
        """Estimate a global pose from coarse equivariant features."""
        super(CoarseRegistration, self).__init__()
        self.acceptance_radius = 0.1
        self.num_refinement_steps = 5
        self.procrustes = WeightedProcrustes(return_transform=True)

    def recompute_correspondence_scores(
        self, ref_corr_points, src_corr_points, corr_scores, estimated_transform
    ):
        aligned_src_corr_points = apply_transform(src_corr_points, estimated_transform)
        corr_residuals = torch.linalg.norm(ref_corr_points - aligned_src_corr_points, dim=1)
        inlier_masks = torch.lt(corr_residuals, self.acceptance_radius)
        new_corr_scores = corr_scores * inlier_masks.float()
        return new_corr_scores

    def extract_fine_transforms(
        self, ref_corr_feats, src_corr_feats, ref_corr_points, src_corr_points
    ):
        point_rotations = solve_local_rotations(src_corr_feats, ref_corr_feats)  # B 3 3
        aligned_src_points = torch.einsum("bmn, bn->bm", point_rotations, src_corr_points)
        t = ref_corr_points - aligned_src_points
        transforms = (
            torch.eye(4, device=ref_corr_feats.device).unsqueeze(0).repeat(t.shape[0], 1, 1)
        )
        transforms[:, :3, :3] = point_rotations
        transforms[:, :3, 3] = t
        return transforms

    def feature_based_hypothesis_proposer(
        self,
        ref_points,
        src_points,
        ref_feats_re,
        src_feats_re,
        ref_corr_indices,
        src_corr_indices,
        corr_scores,
    ):
        ref_corr_points = ref_points[ref_corr_indices]
        src_corr_points = src_points[src_corr_indices]
        ref_corr_feats, src_corr_feats = (
            ref_feats_re[ref_corr_indices],
            src_feats_re[src_corr_indices],
        )

        transformation_hypotheses = self.extract_fine_transforms(
            ref_corr_feats, src_corr_feats, ref_corr_points, src_corr_points
        )

        batch_aligned_src_corr_points = apply_transform(
            src_corr_points.unsqueeze(0), transformation_hypotheses
        )
        batch_corr_residuals = torch.linalg.norm(
            ref_corr_points.unsqueeze(0) - batch_aligned_src_corr_points, dim=2
        )
        batch_inlier_masks = torch.lt(batch_corr_residuals, self.acceptance_radius)  # (P, N)
        ir = batch_inlier_masks.float().mean(dim=1)
        best_index = ir.argmax()
        cur_corr_scores = corr_scores * batch_inlier_masks[best_index].float()

        estimated_transform = self.procrustes(src_corr_points, ref_corr_points, cur_corr_scores)
        for _ in range(self.num_refinement_steps - 1):
            cur_corr_scores = self.recompute_correspondence_scores(
                ref_corr_points, src_corr_points, corr_scores, estimated_transform
            )
            estimated_transform = self.procrustes(src_corr_points, ref_corr_points, cur_corr_scores)

        return estimated_transform

    def forward(
        self,
        ref_points,
        src_points,
        ref_feats,
        src_feats,
        ref_feats_re,
        src_feats_re,
        ref_node_masks,
        src_node_masks,
    ):
        ref_corr_indices, src_corr_indices, corr_scores = match_nodes(
            ref_feats, src_feats, ref_node_masks, src_node_masks, adaptive=False
        )  # (B, K, K)

        estimated_transform = self.feature_based_hypothesis_proposer(
            ref_points,
            src_points,
            ref_feats_re,
            src_feats_re,
            ref_corr_indices,
            src_corr_indices,
            corr_scores,
        )
        return estimated_transform, ref_corr_indices, src_corr_indices
