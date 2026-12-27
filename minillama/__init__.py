"""MiniLLaMA: A clean, from-scratch PyTorch implementation of a modern LLaMA-style LLM."""

from minillama.generate import generate
from minillama.model import ModelConfig, TransformerBlock, TransformerLM
from minillama.optim import AdamW, gradient_clipping, lr_cosine_schedule
from minillama.tokenizer import Tokenizer, train_bpe

__version__ = "0.1.0"

__all__ = [
    "AdamW",
    "ModelConfig",
    "Tokenizer",
    "TransformerBlock",
    "TransformerLM",
    "generate",
    "gradient_clipping",
    "lr_cosine_schedule",
    "train_bpe",
]
