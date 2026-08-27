import json
import tempfile
from pathlib import Path

import torch

from data.encoder import Encoder
from data.sft_dataset import IGNORE_INDEX, SFTDataset, build_sft_dataloader, read_pairs
from data.vocab import Vocab
from tokenizer.trainer import UnigramTrainer
from tokenizer.unigram import train

CORPUS = "tokenizer/tests/fixtures/sample_corpus.txt"
word_freqs = UnigramTrainer(vocab_size=60).count_word_freqs(CORPUS)
enc = Encoder(Vocab(train(word_freqs, vocab_size=60)))
vocab = enc.vocab

tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name)
path = root / "sft.jsonl"
path.write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in [
        {"instruction": "hello", "input": "", "output": "world"},
        {"instruction": "hello there", "input": "world", "output": "hello world"},
        {"instruction": "", "input": "", "output": "dropped, no instruction"},
        {"instruction": "no response", "input": "", "output": "   "},
    ]) + "\n", encoding="utf-8")

# Test 1: empty instruction or response is dropped, input is folded in
pairs = read_pairs(str(path))
assert len(pairs) == 2, pairs
assert pairs[1]["instruction"] == "hello there\nworld"
print("OK: reading pairs")

# Test 2: malformed JSON names the file and line
bad = root / "bad.jsonl"
bad.write_text('{"instruction": "a", "output"\n', encoding="utf-8")
try:
    read_pairs(str(bad))
    raise AssertionError("expected a ValueError")
except ValueError as exc:
    assert "is not valid JSON" in str(exc) and ":1" in str(exc)
print("OK: malformed JSONL rejected")

ds = SFTDataset(str(path), enc, seq_len=32)
sample = ds[0]
ids, labels, mask = sample["input_ids"], sample["labels"], sample["attention_mask"]

# Test 3: shapes and the chat template
assert ids.shape == labels.shape == mask.shape == (32,)
assert ids[0].item() == vocab.user_id
assert vocab.assistant_id in ids.tolist()
print("OK: shapes and chat template")

# Test 4: the prompt is masked and the response is not.
#
# This is the point of the whole file: the model should learn to produce the
# answer, not to echo back the question it was handed.
assistant_at = ids.tolist().index(vocab.assistant_id)
assert (labels[: assistant_at + 1] == IGNORE_INDEX).all(), labels[: assistant_at + 1]
response = labels[assistant_at + 1 :]
assert (response != IGNORE_INDEX).any()
print(f"OK: prompt masked ({assistant_at + 1} positions), response kept")

# Test 5: where labels are not masked they equal input_ids, unshifted.
# The model applies the next-token shift itself; shifting here too would
# train it to predict two tokens ahead.
keep = labels != IGNORE_INDEX
assert torch.equal(labels[keep], ids[keep])
print("OK: labels are an unshifted copy")

# Test 6: the response ends with EOS, so the model learns to stop
real = labels[keep].tolist()
assert real[-1] == vocab.eos_id, real[-1]
print("OK: response terminated by EOS")

# Test 7: padding is masked in all three tensors at once
n_real = int(mask.sum())
assert (ids[n_real:] == vocab.pad_id).all()
assert (labels[n_real:] == IGNORE_INDEX).all()
assert (mask[n_real:] == 0).all()
print(f"OK: padding consistent ({32 - n_real} positions)")

# Test 8: a pair too long to fit is dropped rather than truncated, since a
# truncated response teaches the model to stop mid-sentence
assert len(SFTDataset(str(path), enc, seq_len=4)) == 0
try:
    build_sft_dataloader(str(path), enc, seq_len=4, num_workers=0)
    raise AssertionError("expected a ValueError")
except ValueError as exc:
    assert "no usable pairs" in str(exc)
print("OK: over-long pairs dropped")

# Test 9: batching
batch = next(iter(build_sft_dataloader(str(path), enc, seq_len=32, batch_size=2, num_workers=0)))
assert batch["input_ids"].shape == (2, 32)
assert batch["labels"].shape == (2, 32)
assert batch["attention_mask"].shape == (2, 32)
print("OK: dataloader batching")

tmp.cleanup()
print("\nAll tests passed.")
