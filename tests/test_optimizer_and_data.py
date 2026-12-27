import math
from pathlib import Path

import numpy as np
import torch

from minillama.data import get_batch, serialize_text_to_bin
from minillama.model import Linear, ModelConfig, TransformerLM
from minillama.optim import AdamW, gradient_clipping, lr_cosine_schedule
from minillama.tokenizer import Tokenizer, train_bpe
from minillama.utils import load_checkpoint, save_checkpoint


def test_adamw_matches_pytorch_reference():
    torch.manual_seed(0)
    w_ours = torch.nn.Parameter(torch.randn(8, 8))
    w_ref = torch.nn.Parameter(w_ours.detach().clone())

    opt_ours = AdamW([w_ours], lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    opt_ref = torch.optim.AdamW([w_ref], lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

    for _ in range(10):
        g = torch.randn_like(w_ours)
        w_ours.grad = g.clone()
        w_ref.grad = g.clone()
        opt_ours.step()
        opt_ref.step()

    assert torch.allclose(w_ours, w_ref, atol=1e-6)


def test_cosine_lr_schedule_and_gradient_clipping():
    assert lr_cosine_schedule(0, 1e-3, 1e-4, warmup_iters=10, cosine_cycle_iters=110) == 0.0
    assert math.isclose(lr_cosine_schedule(5, 1e-3, 1e-4, 10, 110), 5e-4)
    assert math.isclose(lr_cosine_schedule(10, 1e-3, 1e-4, 10, 110), 1e-3)
    assert math.isclose(lr_cosine_schedule(60, 1e-3, 1e-4, 10, 110), 5.5e-4, rel_tol=1e-5)
    assert math.isclose(lr_cosine_schedule(150, 1e-3, 1e-4, 10, 110), 1e-4)

    layer = Linear(16, 16)
    (layer(torch.randn(4, 16)) * 100.0).sum().backward()
    pre_norm = gradient_clipping(layer.parameters(), max_l2_norm=1.0)
    assert pre_norm > 1.0
    post_norm = float(layer.weight.grad.norm(2).item())
    assert post_norm <= 1.0 + 1e-4


def test_checkpoint_roundtrip_and_memmap_pipeline(tmp_path: Path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(("hello world! mini llama from scratch.<|endoftext|>\n" * 40), encoding="utf-8")

    vocab, merges = train_bpe(corpus, vocab_size=300, special_tokens=["<|endoftext|>"], num_workers=1)
    tok = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

    bin_path = tmp_path / "train.bin"
    n_tokens = serialize_text_to_bin(tok, corpus, bin_path, buffer_tokens=128)
    assert n_tokens > 64

    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    x, y = get_batch(mm, batch_size=4, context_length=16)
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert torch.equal(x[:, 1:], y[:, :-1])

    cfg = ModelConfig(vocab_size=len(tok.vocab), context_length=16, d_model=32, num_layers=2, num_heads=4)
    m1 = TransformerLM.from_config(cfg)
    o1 = AdamW(m1.parameters(), lr=1e-3)
    m1(x).sum().backward()
    o1.step()

    ckpt_file = tmp_path / "ckpt.pt"
    save_checkpoint(m1, o1, iteration=42, out=ckpt_file, config=cfg)

    m2 = TransformerLM.from_config(cfg)
    o2 = AdamW(m2.parameters(), lr=1e-3)
    restored_step = load_checkpoint(ckpt_file, m2, o2)
    assert restored_step == 42
    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(p1, p2)
