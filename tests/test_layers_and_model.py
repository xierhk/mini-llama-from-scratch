import torch
import torch.nn.functional as F

from minillama.generate import generate
from minillama.model import (
    Embedding,
    Linear,
    ModelConfig,
    RMSNorm,
    RotaryPositionalEmbedding,
    SwiGLU,
    TransformerLM,
    cross_entropy,
    safe_softmax,
)
from minillama.optim import AdamW


def test_linear_and_embedding():
    layer = Linear(16, 32)
    x = torch.randn(4, 10, 16)
    expected = F.linear(x, layer.weight, bias=None)
    assert torch.allclose(layer(x), expected, atol=1e-6)

    emb = Embedding(50, 16)
    ids = torch.tensor([[1, 5, 9], [2, 5, 0]])
    out = emb(ids)
    assert out.shape == (2, 3, 16)
    out.sum().backward()
    assert emb.weight.grad is not None
    # Token ID 3 never appeared; its gradient row must stay zero
    assert torch.all(emb.weight.grad[3] == 0)


def test_rmsnorm_and_swiglu():
    norm = RMSNorm(32, eps=1e-5)
    x = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    y = norm(x)
    assert y.dtype == torch.bfloat16
    assert y.shape == x.shape

    ffn = SwiGLU(32, 64)
    x32 = torch.randn(2, 8, 32)
    ref = F.linear(F.silu(F.linear(x32, ffn.w1.weight)) * F.linear(x32, ffn.w3.weight), ffn.w2.weight)
    assert torch.allclose(ffn(x32), ref, atol=1e-5)


def test_rope_norm_preservation_and_relative_shift_invariance():
    rope = RotaryPositionalEmbedding(theta=10000.0, d_k=16, max_seq_len=64)
    q = torch.randn(1, 1, 16)
    k = torch.randn(1, 1, 16)

    pos_m = torch.tensor([[3]])
    pos_n = torch.tensor([[10]])
    q_m = rope(q, pos_m)
    k_n = rope(k, pos_n)

    # Orthogonal rotation preserves L2 norm
    assert torch.allclose(q_m.norm(), q.norm(), atol=1e-5)

    # Shifting both positions by +c preserves dot product: (R^{m+c} q)^T (R^{n+c} k) == (R^m q)^T (R^n k)
    shift = 15
    q_mc = rope(q, pos_m + shift)
    k_nc = rope(k, pos_n + shift)
    dot_orig = (q_m * k_n).sum()
    dot_shifted = (q_mc * k_nc).sum()
    assert torch.allclose(dot_orig, dot_shifted, atol=1e-5)


def test_safe_softmax_and_cross_entropy_overflow_safety():
    extreme_logits = torch.tensor([[1000.0, 1001.0, 999.0], [-1000.0, -998.0, -1002.0]])
    probs = safe_softmax(extreme_logits, dim=-1)
    assert not torch.isnan(probs).any() and not torch.isinf(probs).any()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-6)

    targets = torch.tensor([1, 1])
    loss = cross_entropy(extreme_logits, targets)
    ref_loss = F.cross_entropy(extreme_logits, targets)
    assert not torch.isnan(loss)
    assert torch.allclose(loss, ref_loss, atol=1e-5)


def test_transformer_causality_overfit_and_generation():
    torch.manual_seed(42)
    cfg = ModelConfig(vocab_size=64, context_length=16, d_model=32, num_layers=2, num_heads=4)
    model = TransformerLM.from_config(cfg)
    model.eval()

    x1 = torch.randint(0, 64, (2, 12))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 7) % 64  # Perturb future tokens from index 8 onward

    with torch.no_grad():
        logits1 = model(x1)
        logits2 = model(x2)
    # Causal mask guarantees positions 0..7 are unaffected by tokens at 8..11
    assert torch.allclose(logits1[:, :8, :], logits2[:, :8, :], atol=1e-5)

    # Single-batch overfit check
    model.train()
    opt = AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    init_loss = None
    final_loss = None
    for _ in range(40):
        logits = model(x1[:, :-1])
        loss = cross_entropy(logits.reshape(-1, cfg.vocab_size), x1[:, 1:].reshape(-1))
        if init_loss is None:
            init_loss = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        final_loss = loss.item()
    assert final_loss < init_loss * 0.3

    # Generation beyond context_length (tests sliding context window cropping + top-p)
    prompt = torch.randint(0, 64, (1, 14))
    generated = generate(model, prompt, max_new_tokens=10, temperature=0.8, top_p=0.9)
    assert generated.shape == (1, 24)
