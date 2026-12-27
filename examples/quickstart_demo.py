"""30-second end-to-end demo: BPE training -> binary serialization -> MiniLLaMA pretraining -> generation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from minillama import AdamW, ModelConfig, Tokenizer, TransformerLM, generate, train_bpe
from minillama.data import get_batch, serialize_text_to_bin
from minillama.model.layers import cross_entropy
from minillama.optim import gradient_clipping, lr_cosine_schedule


SAMPLE_STORIES = (
    "Once upon a time, a curious little fox walked into a quiet forest. "
    "The fox found a bright lantern beside an ancient oak tree.<|endoftext|>\n"
    "Every evening, the lantern glowed warmly and guided travelers safely home.<|endoftext|>\n"
) * 60


def run_demo() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        corpus_path = workdir / "stories.txt"
        corpus_path.write_text(SAMPLE_STORIES, encoding="utf-8")

        print("1. Training Byte-Level BPE tokenizer from scratch...")
        vocab, merges = train_bpe(
            corpus_path,
            vocab_size=320,
            special_tokens=["<|endoftext|>"],
            num_workers=1,
        )
        tokenizer = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

        bin_path = workdir / "train.bin"
        n_tokens = serialize_text_to_bin(tokenizer, corpus_path, bin_path)
        print(f"2. Serialized {n_tokens:,} tokens to memory-mapped {bin_path.name}")

        data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        cfg = ModelConfig(
            vocab_size=len(tokenizer.vocab),
            context_length=32,
            d_model=64,
            num_layers=2,
            num_heads=4,
        )
        model = TransformerLM.from_config(cfg, device=device)
        optimizer = AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        print(f"3. Training MiniLLaMA ({model.num_parameters():,} params) on {device}...")

        max_steps = 80
        for step in range(max_steps):
            lr = lr_cosine_schedule(step, 3e-3, 3e-4, warmup_iters=10, cosine_cycle_iters=max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x, y = get_batch(data, batch_size=16, context_length=cfg.context_length, device=device)
            logits = model(x)
            loss = cross_entropy(
                rearrange(logits, "b s v -> (b s) v"),
                rearrange(y, "b s -> (b s)"),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_clipping(model.parameters(), max_l2_norm=1.0)
            optimizer.step()

            if step % 20 == 0 or step == max_steps - 1:
                print(f"   step {step:03d} | loss = {loss.item():.4f}")

        prompt = "Once upon a time"
        prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        out_ids = generate(
            model,
            prompt_ids,
            max_new_tokens=32,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=tokenizer.token_to_id("<|endoftext|>"),
        )
        print("\n4. Generated sample:")
        print("  ", tokenizer.decode(out_ids[0].tolist()))


if __name__ == "__main__":
    run_demo()
