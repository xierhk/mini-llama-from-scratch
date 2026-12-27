"""Streaming text-to-binary token dataset serializer (writes contiguous uint16/uint32 .bin files)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from minillama.tokenizer.bpe_tokenizer import Tokenizer


def serialize_text_to_bin(
    tokenizer: Tokenizer,
    txt_path: str | Path,
    bin_path: str | Path,
    buffer_tokens: int = 262_144,
) -> int:
    """Stream-encode a UTF-8 text corpus into a flat binary file ready for np.memmap."""
    dtype = np.uint16 if len(tokenizer.vocab) <= 65535 else np.uint32
    dst = Path(bin_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    total_tokens = 0
    buf: list[int] = []

    with open(txt_path, encoding="utf-8") as f_in, open(dst, "wb") as f_out:
        for tok_id in tokenizer.encode_iterable(tqdm(f_in, desc=f"Tokenizing {Path(txt_path).name}")):
            buf.append(tok_id)
            if len(buf) >= buffer_tokens:
                f_out.write(np.asarray(buf, dtype=dtype).tobytes())
                total_tokens += len(buf)
                buf.clear()

        if buf:
            f_out.write(np.asarray(buf, dtype=dtype).tobytes())
            total_tokens += len(buf)
            buf.clear()

    return total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode raw text splits into memory-mappable .bin files.")
    parser.add_argument("--train_input", type=str, required=True, help="Path to training .txt corpus")
    parser.add_argument("--val_input", type=str, default=None, help="Optional path to validation .txt corpus")
    parser.add_argument("--vocab_file", type=str, default="data/tokenizer/vocab.json", help="Path to vocab.json")
    parser.add_argument("--merges_file", type=str, default="data/tokenizer/merges.json", help="Path to merges.json")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory for train.bin / valid.bin")
    parser.add_argument("--special_tokens", type=str, nargs="*", default=["<|endoftext|>"])
    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(
        vocab_filepath=args.vocab_file,
        merges_filepath=args.merges_file,
        special_tokens=args.special_tokens,
    )

    out_dir = Path(args.output_dir)
    n_train = serialize_text_to_bin(tokenizer, args.train_input, out_dir / "train.bin")
    print(f"[Data] Wrote {n_train:,} tokens -> {out_dir / 'train.bin'}")

    if args.val_input:
        n_val = serialize_text_to_bin(tokenizer, args.val_input, out_dir / "valid.bin")
        print(f"[Data] Wrote {n_val:,} tokens -> {out_dir / 'valid.bin'}")


if __name__ == "__main__":
    main()
