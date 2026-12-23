import torch.nn as nn

from symmbreak.modules.embedding import VolumetricPositionEncoding
from symmbreak.modules.layers.cross import CrossMultiHeadAttention
from symmbreak.modules.layers.factory import build_dropout_layer
from symmbreak.modules.layers.output import AttentionOutput


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None):
        super(CrossAttentionLayer, self).__init__()
        self.ri_attention = CrossMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.ri_linear = nn.Linear(d_model, d_model)
        self.dropout = build_dropout_layer(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        ri_input_states,
        ri_memory_states,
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

        ri_hidden_states = self.ri_linear(ri_hidden_states)
        ri_hidden_states = self.dropout(ri_hidden_states)

        output_states = self.norm(ri_hidden_states + ri_input_states)

        return output_states, ri_attention_scores


class CrossTransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None, activation_fn="ReLU"):
        super(CrossTransformerLayer, self).__init__()
        self.attention = CrossAttentionLayer(d_model, num_heads, dropout=dropout)
        self.output = AttentionOutput(d_model, dropout=dropout, activation_fn=activation_fn)

    def forward(
        self,
        ri_input_states,
        ri_memory_states,
        input_pos_embedding,
        memory_pos_embedding,
        memory_weights=None,
        memory_masks=None,
        attention_factors=None,
    ):
        hidden_states, ri_attention_scores = self.attention(
            ri_input_states,
            ri_memory_states,
            input_pos_embedding,
            memory_pos_embedding,
            memory_weights=memory_weights,
            memory_masks=memory_masks,
            attention_factors=attention_factors,
        )
        output_states = self.output(hidden_states)
        return output_states, ri_attention_scores


class PatchTransformer(nn.Module):
    """Alternate self- and cross-attention inside each matched patch pair."""

    def __init__(self, width, num_heads):
        super().__init__()
        self.pos_embedding = VolumetricPositionEncoding(feature_dim=width, voxel_size=0.01)
        self.layers = nn.ModuleList([CrossTransformerLayer(width, num_heads) for _ in range(4)])

    def forward(self, ref_points, src_points, ref, src):
        ref_pe = self.pos_embedding(ref_points)
        src_pe = self.pos_embedding(src_points)
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:
                src, _ = layer(src, src, src_pe, src_pe)
                ref, _ = layer(ref, ref, ref_pe, ref_pe)
            else:
                # The second direction attends to the updated reference features.
                ref, _ = layer(ref, src, None, None)
                src, _ = layer(src, ref, None, None)
        return ref, src


class FineTransformer(nn.Module):
    """Predict per-point descriptors and matchability for the fine matcher."""

    def __init__(self, width, num_heads):
        super().__init__()
        self.transformer = PatchTransformer(width, num_heads)
        self.out_proj = nn.Linear(width, width + 1)

    def forward(self, ref_points, src_points, ref_feats, src_feats):
        ref, src = self.transformer(ref_points, src_points, ref_feats, src_feats)
        ref, src = self.out_proj(ref), self.out_proj(src)
        return ref[..., :-1], src[..., :-1], ref[..., -1].sigmoid(), src[..., -1].sigmoid()
