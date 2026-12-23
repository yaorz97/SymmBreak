"""Rotary cross-attention shared by superpoints and local patches."""

import torch
from einops import rearrange
from torch import nn

from .factory import build_dropout_layer


class CrossMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("The model width must be divisible by the number of heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.proj_q = nn.Linear(d_model, d_model)
        self.proj_k = nn.Linear(d_model, d_model)
        self.proj_v = nn.Linear(d_model, d_model)
        self.dropout = build_dropout_layer(dropout)

    @staticmethod
    def rotate(x, pe):
        if pe is None:
            return x
        orthogonal = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).reshape_as(x)
        return x * pe[..., 0] + orthogonal * pe[..., 1]

    def forward(
        self,
        input_q,
        input_k,
        input_v,
        q_pe,
        k_pe,
        key_weights=None,
        key_masks=None,
        attention_factors=None,
    ):
        def heads(x):
            return rearrange(x, "... n (h c) -> ... h n c", h=self.num_heads)

        q = heads(self.rotate(self.proj_q(input_q), q_pe))
        k = heads(self.rotate(self.proj_k(input_k), k_pe))
        v = heads(self.proj_v(input_v))
        logits = torch.einsum("...hnc,...hmc->...hnm", q, k) / self.head_dim**0.5
        if attention_factors is not None:
            logits = logits * attention_factors.unsqueeze(-3)
        if key_weights is not None:
            logits = logits * key_weights[..., None, None, :]
        if key_masks is not None:
            logits = logits.masked_fill(key_masks[..., None, None, :], float("-inf"))
        weights = self.dropout(logits.softmax(dim=-1))
        return rearrange(weights @ v, "... h n c -> ... n (h c)"), weights
