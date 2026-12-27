"""Memory-mapped autoregressive language modeling batch sampler."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random contiguous (input, next-token-target) windows from a 1D token array or np.memmap."""
    if len(dataset) <= context_length:
        raise ValueError(
            f"Dataset length ({len(dataset)}) must exceed context_length ({context_length})"
        )

    starts = torch.randint(len(dataset) - context_length, (batch_size,))
    x = torch.stack(
        [torch.from_numpy(np.asarray(dataset[i : i + context_length], dtype=np.int64)) for i in starts]
    )
    y = torch.stack(
        [
            torch.from_numpy(np.asarray(dataset[i + 1 : i + 1 + context_length], dtype=np.int64))
            for i in starts
        ]
    )

    if device is not None:
        x = x.to(device)
        y = y.to(device)
    return x, y
