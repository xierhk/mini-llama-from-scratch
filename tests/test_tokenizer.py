from pathlib import Path

from minillama.tokenizer import Tokenizer, save_tokenizer_files, train_bpe


def test_bpe_train_save_load_and_unicode_roundtrip(tmp_path: Path):
    sample_text = (
        "low low low low low <|endoftext|>\n"
        "lower lower widest widest widest\n"
        "newest newest newest newest newest newest\n"
        "大模型从零构建 Byte-Level BPE 分词器 🚀✨\n"
    ) * 20
    corpus_path = tmp_path / "sample.txt"
    corpus_path.write_text(sample_text, encoding="utf-8")

    specials = ["<|endoftext|>", "<|endoftext|><|endoftext|>"]
    vocab, merges = train_bpe(corpus_path, vocab_size=320, special_tokens=specials, num_workers=2)
    assert len(vocab) == 320
    assert len(merges) == 320 - 256 - len(specials)

    save_tokenizer_files(vocab, merges, tmp_path / "tok")
    tok = Tokenizer.from_files(
        tmp_path / "tok" / "vocab.json",
        tmp_path / "tok" / "merges.json",
        special_tokens=specials,
    )

    probe = "newest lower 大模型 🚀 <|endoftext|><|endoftext|> widest <|endoftext|> 生僻字: 龘靐"
    ids = tok.encode(probe)
    assert tok.decode(ids) == probe

    # Overlapping double special token must match the longer special token atomically
    double_id = tok.token_to_id("<|endoftext|><|endoftext|>")
    assert double_id is not None and double_id in ids


def test_long_chunk_heap_merge_matches_short_loop_and_streaming(tmp_path: Path):
    corpus = tmp_path / "repeat.txt"
    corpus.write_text(("abracadabra " * 100) + "\n", encoding="utf-8")
    vocab, merges = train_bpe(corpus, vocab_size=290, special_tokens=["<|endoftext|>"], num_workers=1)

    tok_cached = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"], cache_size=128)
    tok_uncached = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"], cache_size=0)

    # > 64 bytes contiguous word triggers _bpe_merge_long (doubly linked list + min-heap)
    long_word = "abracadabra" * 20
    ids_heap = tok_uncached.encode(long_word)

    # Force short tight-loop path by temporarily raising threshold and verify bit-exact parity
    raw_ids = [tok_uncached._byte_to_id[b] for b in long_word.encode("utf-8")]
    ids_short = list(tok_uncached._bpe_merge_short(raw_ids))
    assert ids_heap == ids_short
    assert tok_cached.decode(tok_cached.encode(long_word)) == long_word

    # Streaming encode_iterable parity
    lines = ["abracadabra <|endoftext|>\n", long_word + "\n", "hello world\n"]
    streamed = list(tok_cached.encode_iterable(lines))
    batch_encoded = tok_cached.encode("".join(lines))
    assert streamed == batch_encoded
