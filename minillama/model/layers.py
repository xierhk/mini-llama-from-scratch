"""Foundational neural network primitives built from scratch on raw PyTorch Parameters."""

from __future__ import annotations

import math

import torch
from einops import rearrange, reduce, repeat
from jaxtyping import Float, Int
from torch import Tensor, nn


class Linear(nn.Module):
    """Bias-free linear projection initialized with truncated Xavier normal weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )
        # Xavier 截断正态初始化（截断在 ±3σ 消除极端离群权重）
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)

    def forward(self, x: Tensor) -> Tensor:
        # 权重按 (out_features, in_features) 行主序存储，等价于 x @ W^T
        return torch.einsum("... i, o i -> ... o", x, self.weight)


class Embedding(nn.Module):
    """Token embedding lookup table initialized with truncated standard normal weights."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation for stability."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        # 半精度下平方求和易溢出，先升至 FP32 归一化后再还原输入 dtype
        in_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        mean_sq = reduce(x_fp32.pow(2), "... d_model -> ... 1", "mean")
        normed = x_fp32 * torch.rsqrt(mean_sq + self.eps)
        return (normed * self.weight.to(torch.float32)).to(in_dtype)


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network: W2(SiLU(W1 x) * W3 x)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.w1(x)
        silu_gate = gate * torch.sigmoid(gate)
        return self.w2(silu_gate * self.w3(x))


def rotate_half(x: Tensor) -> Tensor:
    """Pairwise 2D rotation helper: maps [x1, x2] -> [-x2, x1] along the last axis."""
    # 相邻两维配对交换并前项取负，配合 freqs_paired 原地完成 2x2 正交旋转
    x1, x2 = rearrange(x, "... (d c) -> c ... d", c=2)
    return rearrange(torch.stack((-x2, x1), dim=-1), "... d c -> ... (d c)")


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) with non-persistent sin/cos lookup buffers."""

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError(f"RoPE head dimension d_k must be even, got {d_k}")

        # 各维度对的角频率 theta_k = theta^(-2k/d_k)，外积得全位置旋转角矩阵
        inv_freq = torch.exp(
            -torch.arange(0, d_k, 2, device=device, dtype=torch.float32) * (math.log(theta) / d_k)
        )
        positions = torch.arange(0, max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        # 相邻两维共用同一旋转角：[θ0, θ1] -> [θ0, θ0, θ1, θ1]
        freqs_paired = repeat(freqs, "... d -> ... (d c)", c=2)

        # persistent=False：随模型迁移设备，但不写入 checkpoint 节省存储
        self.register_buffer("cos_cached", freqs_paired.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs_paired.sin(), persistent=False)

    def forward(
        self,
        x: Tensor,
        token_positions: Tensor,
        unsqueeze_dim: int = 0,
    ) -> Tensor:
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]
        if unsqueeze_dim == 1:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        elif unsqueeze_dim == 2:
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
        # 对齐输入精度，避免 BF16/FP16 输入被 FP32 缓存表隐式升精度
        return (x * cos.to(x.dtype)) + (rotate_half(x) * sin.to(x.dtype))


def safe_softmax(x: Tensor, dim: int = -1) -> Tensor:
    """Numerically stable softmax via max-shift subtraction."""
    # Max-Shift 减最大值防 exp 上溢；keepdim=True 保持广播维度对齐
    max_val = x.max(dim=dim, keepdim=True)[0]
    exp_x = torch.exp(x - max_val)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"],
    targets: Int[Tensor, " batch_size"],
) -> Tensor:
    """Numerically stable cross-entropy loss computed directly via LogSumExp."""
    # 直接融合 Log-Sum-Exp 抵消 log(exp)，避免先算 softmax 再取 log(0) 下溢
    batch_size = inputs.size(0)
    max_logits = reduce(inputs, "... vocab -> ... 1", "max")
    shifted = inputs - max_logits
    log_sum_exp = torch.log(reduce(torch.exp(shifted), "b v -> b", "sum"))
    target_logits = inputs[torch.arange(batch_size, device=inputs.device), targets]
    return (log_sum_exp - target_logits + max_logits.squeeze(-1)).mean()
