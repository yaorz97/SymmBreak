"""SymmBreak registration. No transforms or flow labels enter the forward pass."""

import torch
from torch import nn

from .modules.backbone import PAREConvFPN
from .modules.coarse import CoarseRegistration
from .modules.coarse_transformer import GeometricTransformer
from .modules.fine_transformer import FineTransformer
from .modules.fusion import CoarseToFineFusion
from .modules.geometry.knn import knn
from .modules.layers.matching import match_nodes
from .modules.ops.distance import pairwise_distance
from .modules.registration import register


def occupied_nodes(coarse, fine):
    """A node is valid when at least one fine point has it as its nearest node."""
    nearest = pairwise_distance(coarse, fine).min(dim=0).indices
    mask = coarse.new_zeros(len(coarse), dtype=torch.bool)
    mask[nearest] = True
    return mask


class SymmBreak(nn.Module):
    """Inference architecture for the released 4DMatch weights."""

    def __init__(self, *, stable_ties=False):
        super().__init__()
        self.stable_ties = stable_ties
        self.backbone = PAREConvFPN(96, 256, 4, False, "edge_conv", True, False)
        self.transformer = GeometricTransformer(
            768, 192, 192, 4, ["self", "cross"] * 3, 0.05, 15, 3
        )
        self.init_coarse_registration = CoarseRegistration()
        self.c2f_fusion = CoarseToFineFusion(192, 255, 240)
        self.fine_transformer = FineTransformer(width=240, num_heads=4)

    @torch.no_grad()
    def forward(self, batch, *, node_search="torch"):
        def split(x, level):
            n = batch["ref_lengths"][level]
            return x[:n], x[n:]

        points = batch["points"]
        _, source = split(points[0], 0)
        ref_f, src_f = split(points[1], 1)
        ref_c, src_c = split(points[-1], -1)
        nodes = source[batch["node_indices"]]
        ref_mask = occupied_nodes(ref_c, ref_f)
        src_mask = occupied_nodes(src_c, src_f)

        # The backbone predicts invariant features and two equivariant coarse heads.
        vectors_f, features_f, vectors_c, features_c, orientations = self.backbone(batch)
        ref_feat, src_feat = split(features_c, -1)
        ref_vec, src_vec = split(vectors_c, -1)
        ref_ori, src_ori = split(orientations, -1)
        pose, _, _ = self.init_coarse_registration(
            ref_c, src_c, ref_feat, src_feat, ref_vec, src_vec, ref_mask, src_mask
        )
        rotation = pose[:3, :3].T
        translation = pose[:3, 3]
        ref_feat, src_feat = self.transformer(
            ref_c, src_c @ rotation + translation, ref_feat, src_feat, ref_ori, src_ori @ rotation
        )
        ri, si, _ = match_nodes(ref_feat, src_feat, ref_mask, src_mask, adaptive=True)

        # Gather matched patches. Their indices refer to the untransformed point sets.
        ref_idx = knn(ref_c, ref_f, 24)[ri]
        src_idx = knn(src_c, src_f, 24)[si]
        rf, sf = split(features_f, 1)
        rf = self.c2f_fusion(ref_c, ref_f, ref_feat, rf)
        sf = self.c2f_fusion(src_c, src_f, src_feat, sf)
        ref_patches, src_patches = ref_f[ref_idx], src_f[src_idx]
        rf, sf, ref_prob, src_prob = self.fine_transformer(
            ref_patches, src_patches @ rotation + translation, rf[ref_idx], sf[src_idx]
        )
        logits = torch.einsum("bnd,bmd->bnm", rf, sf) / rf.shape[-1] ** 0.5
        scores = (
            logits.softmax(-1) * logits.softmax(1) * ref_prob[:, :, None] * src_prob[:, None, :]
        )
        rv, sv = split(vectors_f, 1)
        result = register(
            ref_f,
            src_f,
            rv,
            sv,
            ref_idx,
            src_idx,
            scores,
            nodes,
            source,
            node_search,
            self.stable_ties,
        )
        result["init_transform"] = pose
        return result


def load_model(checkpoint, *, stable_ties=False):
    """Load the research snapshot or a plain state dictionary, checking every key."""
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = data.get("model", data)
    state = {
        k.replace("transformer.embedding", "transformer.transformer.geo_pose_embedding"): v
        for k, v in state.items()
    }
    model = SymmBreak(stable_ties=stable_ties)
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()
