import json
import tempfile
from pathlib import Path

import torch

from data.dataset import PretrainingDataset, build_pretraining_dataloader, iter_documents
from data.encoder import Encoder
from data.vocab import Vocab
from tokenizer.trainer import UnigramTrainer
from tokenizer.unigram import train

CORPUS = "tokenizer/tests/fixtures/sample_corpus.txt"

word_freqs = UnigramTrainer(vocab_size=60).count_word_freqs(CORPUS)
encoder = Encoder(Vocab(train(word_freqs, vocab_size=60)))

tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name)

# Test 1: .txt, .jsonl and directories all read the same way
(root / "a.txt").write_text("hello world\nsecond line\n", encoding="utf-8")
(root / "b.jsonl").write_text(
    json.dumps({"text": "third doc"}) + "\n" + json.dumps({"text": "fourth doc"}) + "\n",
    encoding="utf-8",
)
assert iter_documents(str(root / "a.txt")) == ["hello world", "second line"]
assert iter_documents(str(root / "b.jsonl")) == ["third doc", "fourth doc"]
assert len(iter_documents(str(root))) == 4  # directory reads both shards
print("OK: document loading")

# Test 2: a malformed shard fails loudly instead of silently dropping data
bad = root / "bad.jsonl"
bad.write_text("{not json}\n", encoding="utf-8")
try:
    iter_documents(str(bad))
    raise AssertionError("expected a ValueError")
except ValueError as exc:
    assert "not valid JSON" in str(exc)
bad.unlink()
print("OK: malformed JSONL rejected")

# Test 3: window count and stride arithmetic
corpus = root / "many.txt"
corpus.write_text("\n".join(["hello world"] * 200), encoding="utf-8")

cache = str(root / "cache")
ds = PretrainingDataset(str(corpus), encoder, seq_len=16, cache_dir=cache)
n_tokens = ds.tokens.numel()
assert len(ds) == 1 + (n_tokens - 16) // 16

overlapped = PretrainingDataset(str(corpus), encoder, seq_len=16, stride=8, cache_dir=None)
assert len(overlapped) == 1 + (n_tokens - 16) // 8
assert overlapped.tokens.numel() == n_tokens  # stride costs no extra memory
print("OK: window count and stride")

# Test 4: labels are an unshifted copy, mask is all ones, shapes are right
sample = ds[0]
assert sample["input_ids"].shape == (16,)
assert torch.equal(sample["input_ids"], sample["labels"])
assert sample["labels"].data_ptr() != sample["input_ids"].data_ptr()  # a copy
assert sample["attention_mask"].sum().item() == 16
assert sample["input_ids"].dtype == torch.long
print("OK: unshifted labels")

# Test 5: consecutive windows tile the stream without gaps or overlap
assert torch.equal(ds[0]["input_ids"], ds.tokens[:16].long())
assert torch.equal(ds[1]["input_ids"], ds.tokens[16:32].long())
print("OK: windows tile the stream")

# Test 6: EOS is emitted at document boundaries
assert (ds.tokens == encoder.vocab.eos_id).sum().item() == 200
no_eos = PretrainingDataset(str(corpus), encoder, seq_len=16, add_eos_between_docs=False, cache_dir=None)
assert (no_eos.tokens == encoder.vocab.eos_id).sum().item() == 0
print("OK: document separators")

# Test 7: out-of-range indexing raises, negative indexing works
assert torch.equal(ds[-1]["input_ids"], ds[len(ds) - 1]["input_ids"])
try:
    ds[len(ds)]
    raise AssertionError("expected an IndexError")
except IndexError:
    pass
print("OK: index bounds")

# Test 8: a corpus shorter than seq_len is an explicit error, not an empty loader
short = root / "short.txt"
short.write_text("hello\n", encoding="utf-8")
assert len(PretrainingDataset(str(short), encoder, seq_len=512, cache_dir=None)) == 0
try:
    build_pretraining_dataloader(str(short), encoder, seq_len=512, num_workers=0, cache_dir=None)
    raise AssertionError("expected a ValueError")
except ValueError as exc:
    assert "fewer than seq_len" in str(exc)
print("OK: corpus shorter than seq_len")

# Test 9: the DataLoader batches correctly
loader = build_pretraining_dataloader(
    str(corpus), encoder, seq_len=16, batch_size=4, num_workers=0, cache_dir=None
)
batch = next(iter(loader))
assert batch["input_ids"].shape == (4, 16)
assert torch.equal(batch["input_ids"], batch["labels"])
print("OK: dataloader batching")

# Test 10: cache tra ve dung stream, va doi vocab thi cache phai mien nhiem
cached = PretrainingDataset(str(corpus), encoder, seq_len=16, cache_dir=cache)
assert torch.equal(cached.tokens, ds.tokens)
key_before = ds._cache_key()

other = Encoder(Vocab({**train(word_freqs, vocab_size=40), "▁zzz": -9.0}))
other_ds = PretrainingDataset(str(corpus), other, seq_len=16, cache_dir=cache)
assert other_ds._cache_key() != key_before, "doi vocab ma cache key khong doi"
print("OK: cache dung stream, va doi theo vocab")

tmp.cleanup()
print("\nAll tests passed.")
