"""Pre-Norm Decoder-Only LLaMA-style Transformer Language Model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from minillama.model.attention import MultiHeadSelfAttentionWithRoPE
from minillama.model.layers import Embedding, Linear, RMSNorm, SwiGLU


def compute_swiglu_d_ff(d_model: int, multiple_of: int = 64) -> int:
    """Compute hardware-aligned SwiGLU intermediate size (~8/3 * d_model rounded to multiple_of)."""
    return int(round((d_model * 8 / 3) / multiple_of)) * multiple_of


@dataclass
class ModelConfig:
    """Configuration for TransformerLM."""

    vocab_size: int = 10000
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 8
    d_ff: int | None = None
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_ff is None:
            self.d_ff = compute_swiglu_d_ff(self.d_model)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer decoder block (RMSNorm -> Causal MHA w/ RoPE -> Residual -> RMSNorm -> SwiGLU -> Residual)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float = 10000.0,
        norm_eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=norm_eps, device=device, dtype=dtype)
        self.mha = MultiHeadSelfAttentionWithRoPE(
            d_model=d_model,
            num_heads=num_heads,
            theta=theta,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
        )
        self.norm2 = RMSNorm(d_model, eps=norm_eps, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        if token_positions is None:
            batch_size, seq_len, _ = x.shape
            positions = torch.arange(seq_len, device=x.device)
            token_positions = positions.unsqueeze(0).expand(batch_size, -1)

        h = x + self.mha(self.norm1(x), token_positions)
        return h + self.ffn(self.norm2(h))


class TransformerLM(nn.Module):
    """Decoder-only Transformer Language Model (LLaMA-style architecture)."""

    def __init__(
        self,
        vocab_size: int = 10000,
        context_length: int = 256,
        d_model: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        d_ff: int | None = None,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        resolved_d_ff = d_ff if d_ff is not None else compute_swiglu_d_ff(d_model)
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = resolved_d_ff
        self.rope_theta = rope_theta

        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=resolved_d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                    norm_eps=norm_eps,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model, eps=norm_eps, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TransformerLM:
        return cls(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            d_model=config.d_model,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            rope_theta=config.rope_theta,
            norm_eps=config.norm_eps,
            device=device,
            dtype=dtype,
        )

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Return total trainable parameter count (optionally excluding token embeddings)."""
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.token_embeddings.weight.numel()
        return total

    def forward(self, in_indices: Tensor) -> Tensor:
        batch_size, seq_len = in_indices.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds model context_length ({self.context_length})"
            )

        positions = torch.arange(seq_len, device=in_indices.device)
        token_positions = positions.unsqueeze(0).expand(batch_size, -1)

        x = self.token_embeddings(in_indices)
        for block in self.blocks:
            x = block(x, token_positions)

        x = self.ln_final(x)
        return self.lm_head(x)
