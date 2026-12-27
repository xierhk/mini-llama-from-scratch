"""Unified single-GPU / CPU / multi-GPU DDP (torchrun) pretraining script for MiniLLaMA."""

from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import torch
import torch.distributed as dist
from einops import rearrange
from torch.nn.parallel import DistributedDataParallel as DDP

from minillama.data.dataset import get_batch
from minillama.model.layers import cross_entropy
from minillama.model.transformer import ModelConfig, TransformerLM
from minillama.optim.adamw import AdamW, gradient_clipping, lr_cosine_schedule
from minillama.utils.checkpoint import load_checkpoint, save_checkpoint
from minillama.utils.logger import ExperimentLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain MiniLLaMA (CPU, single-GPU, or torchrun DDP).")
    parser.add_argument("--train_data", type=str, default="data/train.bin", help="Path to train.bin")
    parser.add_argument("--val_data", type=str, default="data/valid.bin", help="Path to valid.bin")
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=None, help="SwiGLU hidden size (defaults to ~8/3 * d_model)")
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--max_lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_iters", type=int, default=500)
    parser.add_argument("--cosine_iters", type=int, default=5000)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--eval_iters", type=int, default=10)
    parser.add_argument("--ckpt_path", type=str, default="checkpoints/model_latest.pt")
    parser.add_argument("--best_ckpt_path", type=str, default="checkpoints/model_best.pt")
    parser.add_argument("--overfit_single_batch", action="store_true", help="Sanity-check by overfitting 1 batch")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases telemetry")
    parser.add_argument("--wandb_project", type=str, default="minillama")
    parser.add_argument("--exp_note", type=str, default="baseline")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ddp = int(os.environ.get("RANK", "-1")) != -1
    if ddp:
        dist.init_process_group(backend="nccl")
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0
        seed_offset = ddp_rank
    else:
        master_process = True
        seed_offset = 0
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(args.seed + seed_offset)

    token_dtype = np.uint16 if args.vocab_size <= 65535 else np.uint32
    train_data = np.memmap(os.path.abspath(args.train_data), dtype=token_dtype, mode="r")
    val_path = os.path.abspath(args.val_data)
    val_data = np.memmap(val_path, dtype=token_dtype, mode="r") if os.path.exists(val_path) else train_data

    config = ModelConfig(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    )
    model: torch.nn.Module = TransformerLM.from_config(config, device=device)
    raw_model: TransformerLM = model  # type: ignore[assignment]

    if master_process:
        total_p = raw_model.num_parameters()
        non_emb_p = raw_model.num_parameters(non_embedding=True)
        print(
            f"[MiniLLaMA] Device={device} | DDP={ddp} | Params={total_p / 1e6:.2f}M "
            f"(non-embedding={non_emb_p / 1e6:.2f}M)"
        )

    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])
        raw_model = model.module  # type: ignore[assignment]

    optimizer = AdamW(raw_model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay)

    ckpt_path_abs = os.path.abspath(args.ckpt_path)
    best_ckpt_path_abs = os.path.abspath(args.best_ckpt_path)
    start_iter = 0
    best_val_loss = float("inf")
    if os.path.exists(ckpt_path_abs):
        start_iter = load_checkpoint(ckpt_path_abs, raw_model, optimizer)
        if master_process:
            print(f"[MiniLLaMA] Resumed checkpoint from step {start_iter}: {ckpt_path_abs}")

    run_name = (
        f"[{args.exp_note}]-D{config.d_model}-L{config.num_layers}-H{config.num_heads}"
        f"-LR{args.max_lr}-BS{args.batch_size}-Ctx{config.context_length}"
    )
    logger = (
        ExperimentLogger(
            project_name=args.wandb_project,
            config=vars(args),
            run_name=run_name,
            enabled=args.wandb,
        )
        if master_process
        else None
    )

    fixed_batch = (
        get_batch(train_data, args.batch_size, config.context_length, device)
        if args.overfit_single_batch
        else None
    )

    for step in range(start_iter, args.max_iters):
        lr = lr_cosine_schedule(step, args.max_lr, args.min_lr, args.warmup_iters, args.cosine_iters)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        x, y = (
            fixed_batch
            if fixed_batch is not None
            else get_batch(train_data, args.batch_size, config.context_length, device)
        )

        logits = model(x)
        loss = cross_entropy(
            rearrange(logits, "b s v -> (b s) v"),
            rearrange(y, "b s -> (b s)"),
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = gradient_clipping(raw_model.parameters(), max_l2_norm=args.max_grad_norm)
        optimizer.step()

        if step % args.log_interval == 0 and master_process:
            weight_sq = sum(p.data.norm(2).item() ** 2 for p in raw_model.parameters() if p.requires_grad)
            weight_norm = weight_sq**0.5
            print(
                f"Step {step:05d}/{args.max_iters} | loss={loss.item():.4f} | "
                f"lr={lr:.2e} | grad_norm={grad_norm:.3f}"
            )
            if logger is not None:
                logger.log_metrics(
                    step=step,
                    train_loss=loss.item(),
                    lr=lr,
                    grad_norm=grad_norm,
                    weight_norm=weight_norm,
                )

        # All DDP ranks must enter evaluation together to keep collective state synchronized
        is_last_step = step == args.max_iters - 1
        should_eval = (step > start_iter and step % args.eval_interval == 0) or is_last_step
        if should_eval and not args.overfit_single_batch:
            model.eval()
            with torch.inference_mode():
                val_losses = []
                for _ in range(args.eval_iters):
                    xv, yv = get_batch(val_data, args.batch_size, config.context_length, device)
                    v_loss = cross_entropy(
                        rearrange(model(xv), "b s v -> (b s) v"),
                        rearrange(yv, "b s -> (b s)"),
                    )
                    val_losses.append(v_loss.item())
                val_loss = float(sum(val_losses) / len(val_losses))
            model.train()

            if master_process:
                print(f"[Eval] Step {step:05d} | val_loss={val_loss:.4f}")
                if logger is not None:
                    logger.log_metrics(step=step, val_loss=val_loss)

                os.makedirs(os.path.dirname(ckpt_path_abs), exist_ok=True)
                save_checkpoint(raw_model, optimizer, step, ckpt_path_abs, config=config)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    os.makedirs(os.path.dirname(best_ckpt_path_abs), exist_ok=True)
                    shutil.copyfile(ckpt_path_abs, best_ckpt_path_abs)
                    print(f"[Checkpoint] New best model (val_loss={best_val_loss:.4f}) -> {best_ckpt_path_abs}")

    if master_process and args.overfit_single_batch:
        os.makedirs(os.path.dirname(ckpt_path_abs), exist_ok=True)
        save_checkpoint(raw_model, optimizer, args.max_iters, ckpt_path_abs, config=config)
        print(f"[Checkpoint] Saved overfit checkpoint -> {ckpt_path_abs}")

    if logger is not None:
        logger.finish()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
