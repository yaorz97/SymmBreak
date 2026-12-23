import torch.nn as nn

from symmbreak.modules.embedding import GeometricStructureEmbedding, VolumetricPositionEncoding
from symmbreak.modules.layers.attention import RPETransformerLayer
from symmbreak.modules.layers.cross import CrossMultiHeadAttention
from symmbreak.modules.layers.factory import build_dropout_layer
from symmbreak.modules.layers.output import AttentionOutput


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None):
        super(CrossAttentionLayer, self).__init__()
        self.ri_attention = CrossMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.re_attention = CrossMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.ri_linear = nn.Linear(d_model, d_model)
        self.re_linear = nn.Linear(d_model, d_model)
        self.dropout = build_dropout_layer(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        ri_input_states,
        ri_memory_states,
        re_input_states,
        re_memory_states,
        input_pos_embedding,
        memory_pos_embedding,
        memory_weights=None,
        memory_masks=None,
        attention_factors=None,
    ):
        ri_hidden_states, ri_attention_scores = self.ri_attention(
            ri_input_states,
            ri_memory_states,
            ri_memory_states,
            input_pos_embedding,
            memory_pos_embedding,
            key_weights=memory_weights,
            key_masks=memory_masks,
            attention_factors=attention_factors,
        )
        re_hidden_states, re_attention_scores = self.re_attention(
            re_input_states,
            re_memory_states,
            re_memory_states,
            input_pos_embedding,
            memory_pos_embedding,
            key_weights=memory_weights,
            key_masks=memory_masks,
            attention_factors=attention_factors,
        )
        ri_hidden_states = self.ri_linear(ri_hidden_states)
        ri_hidden_states = self.dropout(ri_hidden_states)

        re_hidden_states = self.re_linear(re_hidden_states)
        re_hidden_states = self.dropout(re_hidden_states)

        output_states = self.norm(ri_hidden_states + re_hidden_states + ri_input_states)

        return output_states, re_attention_scores, ri_attention_scores


class CrossTransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None, activation_fn="ReLU"):
        super(CrossTransformerLayer, self).__init__()
        self.attention = CrossAttentionLayer(d_model, num_heads, dropout=dropout)
        self.output = AttentionOutput(d_model, dropout=dropout, activation_fn=activation_fn)

    def forward(
        self,
        ri_input_states,
        ri_memory_states,
        re_input_states,
        re_memory_states,
        input_pos_embedding=None,
        memory_pos_embedding=None,
        memory_weights=None,
        memory_masks=None,
        attention_factors=None,
    ):
        hidden_states, re_attention_scores, ri_attention_scores = self.attention(
            ri_input_states,
            ri_memory_states,
            re_input_states,
            re_memory_states,
            input_pos_embedding,
            memory_pos_embedding,
            memory_weights=memory_weights,
            memory_masks=memory_masks,
            attention_factors=attention_factors,
        )
        output_states = self.output(hidden_states)
        return output_states, re_attention_scores, ri_attention_scores


class RPEConditionalTransformer(nn.Module):
    def __init__(
        self,
        blocks,
        d_model,
        num_heads,
        sigma_d,
        sigma_a,
        angle_k,
        dropout=None,
        activation_fn="ReLU",
    ):
        super(RPEConditionalTransformer, self).__init__()
        self.blocks = blocks
        self.pos_embedding = VolumetricPositionEncoding(feature_dim=d_model, voxel_size=0.04)
        self.geo_pose_embedding = GeometricStructureEmbedding(
            d_model // 2, sigma_d, sigma_a, angle_k, reduction_a="max"
        )
        layers = []
        for block in self.blocks:
            if block == "self":
                layers.append(
                    RPETransformerLayer(
                        d_model, num_heads, dropout=dropout, activation_fn=activation_fn
                    )
                )
            if block == "cross":
                layers.append(
                    CrossTransformerLayer(
                        d_model, num_heads, dropout=dropout, activation_fn=activation_fn
                    )
                )

        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        ref_points_c,
        src_points_c,
        ri_ref_feats,
        ri_src_feats,
        re_ref_feats,
        re_src_feats,
        masks0=None,
        masks1=None,
    ):
        src_geo_embeddings = self.geo_pose_embedding(src_points_c.unsqueeze(0)).squeeze(0)
        ref_geo_embeddings = self.geo_pose_embedding(ref_points_c.unsqueeze(0)).squeeze(0)
        ref_pe_embeddings = self.pos_embedding(ref_points_c)
        src_pe_embeddings = self.pos_embedding(src_points_c)
        re_ref_feats_f = re_ref_feats.reshape(re_ref_feats.shape[0], -1)
        re_src_feats_f = re_src_feats.reshape(re_src_feats.shape[0], -1)

        for layer_idx, block in enumerate(self.blocks):
            if block == "self":
                ri_src_feats, scores0 = self.layers[layer_idx](
                    ri_src_feats, ri_src_feats, src_geo_embeddings, memory_masks=masks0
                )
                ri_ref_feats, scores1 = self.layers[layer_idx](
                    ri_ref_feats, ri_ref_feats, ref_geo_embeddings, memory_masks=masks1
                )

            if block == "cross":
                ri_ref_feats, re_scores_s2r, ri_scores_s2r = self.layers[layer_idx](
                    ri_ref_feats,
                    ri_src_feats,
                    re_ref_feats_f,
                    re_src_feats_f,
                    ref_pe_embeddings,
                    src_pe_embeddings,
                    memory_masks=masks0,
                )
                ri_src_feats, re_scores_r2s, ri_scores_r2s = self.layers[layer_idx](
                    ri_src_feats,
                    ri_ref_feats,
                    re_src_feats_f,
                    re_ref_feats_f,
                    src_pe_embeddings,
                    ref_pe_embeddings,
                    memory_masks=masks1,
                )

        return ri_ref_feats, ri_src_feats


class GeometricTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        blocks,
        sigma_d,
        sigma_a,
        angle_k,
        dropout=None,
        activation_fn="ReLU",
    ):
        r"""Geometric Transformer (GeoTransformer).

        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            sigma_d: temperature of distance
            sigma_a: temperature of angles
            angle_k: number of nearest neighbors for angular embedding
            activation_fn: activation function

        """
        super(GeometricTransformer, self).__init__()

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = RPEConditionalTransformer(
            blocks,
            hidden_dim,
            num_heads,
            sigma_d,
            sigma_a,
            angle_k,
            dropout=dropout,
            activation_fn=activation_fn,
        )
        self.out_proj = nn.Linear(hidden_dim, output_dim + 1)

    def forward(
        self,
        ref_points_c,
        src_points_c,
        ri_ref_feats,
        ri_src_feats,
        re_ref_feats,
        re_src_feats,
        ref_masks=None,
        src_masks=None,
    ):
        r"""Geometric Transformer

        Args:
            ref_points (Tensor): (B, N, 3)
            src_points (Tensor): (B, M, 3)
            ref_feats (Tensor): (B, N, C)
            src_feats (Tensor): (B, M, C)
            ref_masks (Optional[BoolTensor]): (B, N)
            src_masks (Optional[BoolTensor]): (B, M)

        Returns:
            ref_feats: torch.Tensor (B, N, C)
            src_feats: torch.Tensor (B, M, C)
        """

        ri_ref_feats = self.in_proj(ri_ref_feats)
        ri_src_feats = self.in_proj(ri_src_feats)

        ref_feats, src_feats = self.transformer(
            ref_points_c,
            src_points_c,
            ri_ref_feats,
            ri_src_feats,
            re_ref_feats,
            re_src_feats,
            masks0=ref_masks,
            masks1=src_masks,
        )
        ref_feats = self.out_proj(ref_feats)
        src_feats = self.out_proj(src_feats)

        # The last channel is the training-time overlap logit.
        return ref_feats[:, :-1], src_feats[:, :-1]
