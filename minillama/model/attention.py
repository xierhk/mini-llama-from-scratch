"""Causal Scaled Dot-Product and Multi-Head Self-Attention with RoPE."""

from __future__ import annotations

import math

import torch
from einops import einsum, rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from minillama.model.layers import Linear, RotaryPositionalEmbedding, safe_softmax


def scaled_dot_product_attention(
    q: Float[Tensor, "... queries d_k"],
    k: Float[Tensor, "... keys d_k"],
    v: Float[Tensor, "... keys d_v"],
    mask: Bool[Tensor, "... queries keys"] | None = None,
) -> Float[Tensor, "... queries d_v"]:
    """Scaled dot-product attention with optional boolean mask (False = masked out)."""
    scores = einsum(q, k, "... queries d_k, ... keys d_k -> ... queries keys")
    # 除以 sqrt(d_k) 抑制点积方差随维度放大，避免 Softmax 饱和梯度消失
    scores = scores / math.sqrt(q.size(-1))
    if mask is not None:
        # 掩码 False 位置置 -inf，经 Softmax 后权重严格归零
        scores = scores.masked_fill(~mask, -torch.inf)
    attn_weights = safe_softmax(scores, dim=-1)
    return attn_weights @ v


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention without positional embeddings."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.qkv_proj = Linear(d_model, d_model * 3, device=device, dtype=dtype)
        self.o_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.size(-2)
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(q, k, v, causal_mask)
        out = rearrange(out, "b h s d -> b s (h d)")
        return self.o_proj(out)


class MultiHeadSelfAttentionWithRoPE(nn.Module):
    """Causal multi-head self-attention applying RoPE exclusively to Query and Key."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float = 10000.0,
        max_seq_len: int = 2048,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.theta = theta
        self.max_seq_len = max_seq_len
        d_k = d_model // num_heads

        self.qkv_proj = Linear(d_model, d_model * 3, device=device, dtype=dtype)
        self.o_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.rope = RotaryPositionalEmbedding(theta=theta, d_k=d_k, max_seq_len=max_seq_len, device=device)

    def forward(
        self,
        x: Tensor,
        token_positions: Int[Tensor, "... sequence_length"],
    ) -> Tensor:
        seq_len = x.size(-2)
        # 合并 QKV 投影为单次矩阵乘以提升访存效率，再沿最后一维切分
        q, k, v = torch.chunk(self.qkv_proj(x), chunks=3, dim=-1)

        # 将头维度 H 提前至 S 之前作为并行批次维：(B, S, D) -> (B, H, S, d_k)
        q = rearrange(q, "b ... (h d) -> b h ... d", h=self.num_heads)
        k = rearrange(k, "b ... (h d) -> b h ... d", h=self.num_heads)
        v = rearrange(v, "b ... (h d) -> b h ... d", h=self.num_heads)

        # RoPE 仅作用于 Q/K（编码相对位置），不作用于 V 以免污染语义特征
        q = self.rope(q, token_positions, unsqueeze_dim=1)
        k = self.rope(k, token_positions, unsqueeze_dim=1)

        # 下三角因果掩码：仅允许位置 i 关注 j <= i，防止未来 token 泄漏
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(q, k, v, causal_mask)
        out = rearrange(out, "b h s d -> b s (h d)")
        return self.o_proj(out)
