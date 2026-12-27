"""Autoregressive text generation with Temperature scaling, Top-p (Nucleus) sampling, and CLI."""

from __future__ import annotations

import argparse

import torch

from minillama.model.layers import safe_softmax
from minillama.model.transformer import ModelConfig, TransformerLM
from minillama.tokenizer.bpe_tokenizer import Tokenizer


@torch.no_grad()
def generate(
    model: TransformerLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """Autoregressively sample tokens with sliding context-window cropping, temperature, and top-p."""
    was_training = model.training
    model.eval()
    context_limit = getattr(model, "context_length", None)

    for _ in range(max_new_tokens):
        idx_cond = (
            input_ids[:, -context_limit:]
            if context_limit is not None and input_ids.size(1) > context_limit
            else input_ids
        )
        logits = model(idx_cond)
        next_token_logits = logits[:, -1, :]

        if temperature <= 0.0:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        else:
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature

            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(safe_softmax(sorted_logits, dim=-1), dim=-1)

                sorted_mask = cumulative_probs > top_p
                sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                sorted_mask[..., 0] = False

                remove_mask = torch.zeros_like(sorted_mask).scatter(
                    dim=-1, index=sorted_indices, src=sorted_mask
                )
                next_token_logits = next_token_logits.masked_fill(remove_mask, -torch.inf)

            probs = safe_softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_token], dim=-1)
        if eos_token_id is not None and torch.all(next_token == eos_token_id):
            break

    if was_training:
        model.train()
    return input_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained MiniLLaMA checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--vocab_file", type=str, default="data/tokenizer/vocab.json")
    parser.add_argument("--merges_file", type=str, default="data/tokenizer/merges.json")
    parser.add_argument("--prompt", type=str, default="Once upon a time", help="Input prompt string")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(
        args.vocab_file,
        args.merges_file,
        special_tokens=["<|endoftext|>"],
    )
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**payload["config"]) if "config" in payload else ModelConfig(vocab_size=len(tokenizer.vocab))

    model = TransformerLM.from_config(cfg, device=args.device)
    model.load_state_dict(payload["model"])

    prompt_ids = tokenizer.encode(args.prompt) or [0]
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    output_ids = generate(
        model=model,
        input_ids=input_tensor,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=eos_id,
    )
    print(tokenizer.decode(output_ids[0].tolist()))


if __name__ == "__main__":
    main()
