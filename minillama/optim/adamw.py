"""From-scratch decoupled AdamW optimizer, cosine LR schedule with warmup, and L2 gradient clipping."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import torch
from torch.optim import Optimizer


class AdamW(Optimizer):
    """Decoupled Weight Decay Adam optimizer (Loshchilov & Hutter, 2019) built directly on torch.optim.Optimizer."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                # 解耦权重衰减：直接收缩参数本身，避免混入梯度被二阶矩自适应缩放
                if weight_decay != 0.0:
                    p.sub_(p, alpha=lr * weight_decay)

                # 更新一阶动量 m_t 与二阶矩估计 v_t
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # 将偏差校正系数合并入等效步长，减少张量临时分配
                bias_correction1 = 1.0 - beta1**t
                bias_correction2 = 1.0 - beta2**t
                step_size = lr * math.sqrt(bias_correction2) / bias_correction1

                denom = exp_avg_sq.sqrt().add_(eps)
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """Linear warmup followed by cosine annealing down to min_learning_rate."""
    if it < warmup_iters:
        return max_learning_rate * it / max(1, warmup_iters)
    if it <= cosine_cycle_iters:
        span = max(1, cosine_cycle_iters - warmup_iters)
        progress = math.pi * (it - warmup_iters) / span
        return min_learning_rate + 0.5 * (1.0 + math.cos(progress)) * (
            max_learning_rate - min_learning_rate
        )
    return min_learning_rate


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
    eps: float = 1e-6,
) -> float:
    """Clip global L2 norm of parameter gradients in-place and return pre-clip norm."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0

    # 跨全部参数统一计算全局 L2 范数并等比例缩放，保持梯度方向不变
    total_norm = torch.sqrt(torch.stack([torch.linalg.vector_norm(g) ** 2 for g in grads]).sum())
    norm_val = float(total_norm.item())
    if norm_val > max_l2_norm:
        clip_coef = max_l2_norm / (total_norm + eps)
        for g in grads:
            g.mul_(clip_coef)
    return norm_val
