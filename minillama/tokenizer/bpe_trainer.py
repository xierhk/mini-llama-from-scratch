"""Multiprocess Byte-Level BPE Trainer with inverted-index incremental delta updates."""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import BinaryIO

import regex

GPT2_PATTERN = regex.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """Locate safe byte offsets aligned to a delimiter so chunks can be pre-tokenized in parallel."""
    if desired_num_chunks <= 1:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        return [0, size]

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    if file_size == 0:
        return [0]

    chunk_size = max(1, file_size // desired_num_chunks)
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096
    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def _worker_count_chunk(task: tuple[str, int, int, list[str]]) -> Counter[tuple[int, ...]]:
    input_path, start, end, special_tokens = task
    local_wf: Counter[tuple[int, ...]] = Counter()
    special_set = set(special_tokens)

    if special_tokens:
        sorted_specials = sorted(special_set, key=len, reverse=True)
        escaped = "|".join(regex.escape(tok) for tok in sorted_specials)
        split_pattern = regex.compile(f"({escaped})")
    else:
        split_pattern = None

    with open(input_path, "rb") as f:
        f.seek(start)
        raw_bytes = f.read(end - start)

    text_chunk = raw_bytes.decode("utf-8", errors="ignore")
    segments = split_pattern.split(text_chunk) if split_pattern else [text_chunk]

    for segment in segments:
        if not segment or segment in special_set:
            continue
        for match in GPT2_PATTERN.finditer(segment):
            local_wf[tuple(match.group().encode("utf-8"))] += 1

    return local_wf


def _count_pretokens(
    input_path: str,
    special_tokens: list[str],
    num_workers: int,
) -> Counter[tuple[int, ...]]:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Training corpus not found: {input_path}")

    with open(input_path, "rb") as f:
        split_bytes = special_tokens[0].encode("utf-8") if special_tokens else b"\n"
        boundaries = find_chunk_boundaries(f, max(1, num_workers * 2), split_bytes)

    tasks = [
        (input_path, start, end, special_tokens)
        for start, end in itertools.pairwise(boundaries)
        if end > start
    ]
    if not tasks:
        return Counter()

    if num_workers <= 1 or len(tasks) == 1:
        results = [_worker_count_chunk(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(num_workers, len(tasks))) as pool:
            results = pool.map(_worker_count_chunk, tasks)

    global_wf: Counter[tuple[int, ...]] = Counter()
    for local_wf in results:
        global_wf.update(local_wf)
    return global_wf


def _replace_pair_in_word(
    word: tuple[int, ...],
    target_pair: tuple[int, int],
    new_token_id: int,
) -> tuple[int, ...]:
    merged: list[int] = []
    i = 0
    n = len(word)
    p0, p1 = target_pair
    while i < n:
        if i < n - 1 and word[i] == p0 and word[i + 1] == p1:
            merged.append(new_token_id)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] | None = None,
    num_workers: int | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a Byte-Level BPE tokenizer using inverted-index incremental pair frequency updates."""
    specials = list(special_tokens) if special_tokens else []
    min_vocab = 256 + len(specials)
    if vocab_size < min_vocab:
        raise ValueError(f"vocab_size ({vocab_size}) must be at least 256 + len(special_tokens) ({min_vocab})")

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for idx, token in enumerate(specials):
        vocab[256 + idx] = token.encode("utf-8")

    if num_workers is None:
        num_workers = max(1, (os.cpu_count() or 2) - 1)

    word_freqs = _count_pretokens(str(input_path), specials, num_workers=num_workers)

    pair_freqs: Counter[tuple[int, int]] = Counter()
    pair_to_words: defaultdict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
    for word, freq in word_freqs.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_freqs[pair] += freq
            pair_to_words[pair].add(word)

    merges: list[tuple[bytes, bytes]] = []
    for new_id in range(len(vocab), vocab_size):
        if not pair_freqs:
            break

        # Break frequency ties deterministically by lexicographical byte order
        top_pair = max(pair_freqs, key=lambda p: (pair_freqs[p], vocab[p[0]], vocab[p[1]]))
        token_a, token_b = vocab[top_pair[0]], vocab[top_pair[1]]
        vocab[new_id] = token_a + token_b
        merges.append((token_a, token_b))

        affected_words = list(pair_to_words[top_pair])
        for old_word in affected_words:
            freq = word_freqs.pop(old_word)
            for j in range(len(old_word) - 1):
                old_pair = (old_word[j], old_word[j + 1])
                pair_freqs[old_pair] -= freq
                if pair_freqs[old_pair] <= 0:
                    pair_freqs.pop(old_pair, None)
                pair_to_words[old_pair].discard(old_word)

            new_word = _replace_pair_in_word(old_word, top_pair, new_id)
            if new_word in word_freqs:
                word_freqs[new_word] += freq
            else:
                word_freqs[new_word] = freq

            for j in range(len(new_word) - 1):
                new_pair = (new_word[j], new_word[j + 1])
                pair_freqs[new_pair] += freq
                pair_to_words[new_pair].add(new_word)

        pair_to_words.pop(top_pair, None)

    return vocab, merges


def save_tokenizer_files(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Serialize vocab and merges to JSON using lossless latin-1 byte strings."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocab_path = out / "vocab.json"
    merges_path = out / "merges.json"

    vocab_json = {str(k): v.decode("latin-1") for k, v in vocab.items()}
    merges_json = [[a.decode("latin-1"), b.decode("latin-1")] for a, b in merges]

    vocab_path.write_text(json.dumps(vocab_json, indent=2, ensure_ascii=False), encoding="utf-8")
    merges_path.write_text(json.dumps(merges_json, indent=2, ensure_ascii=False), encoding="utf-8")
    return vocab_path, merges_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Byte-Level BPE tokenizer on a raw UTF-8 corpus.")
    parser.add_argument("--input", type=str, required=True, help="Path to raw UTF-8 training text")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/tokenizer",
        help="Output directory for vocab.json & merges.json",
    )
    parser.add_argument("--vocab_size", type=int, default=10000, help="Target vocabulary size")
    parser.add_argument(
        "--special_tokens",
        type=str,
        nargs="*",
        default=["<|endoftext|>"],
        help="Special tokens preserved atomically",
    )
    parser.add_argument("--num_workers", type=int, default=None, help="Worker processes for pre-tokenization")
    args = parser.parse_args()

    print(f"[BPE] Training tokenizer on {args.input} (target vocab_size={args.vocab_size})...")
    vocab, merges = train_bpe(
        input_path=args.input,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
        num_workers=args.num_workers,
    )
    vocab_path, merges_path = save_tokenizer_files(vocab, merges, args.output_dir)
    print(f"[BPE] Saved {len(vocab)} vocab entries -> {vocab_path}")
    print(f"[BPE] Saved {len(merges)} merge rules  -> {merges_path}")


if __name__ == "__main__":
    main()
