from tokenizer.trainer import UnigramTrainer
from tokenizer.unigram import train

from data.encoder import Encoder
from data.vocab import EOS_ID, PAD_ID, SPECIAL_TOKENS, SPECIAL_TOKEN_IDS, Vocab

corpus_path = "tokenizer/tests/fixtures/sample_corpus.txt"

word_freqs = UnigramTrainer(vocab_size=60).count_word_freqs(corpus_path)
scores = train(word_freqs, vocab_size=60)
vocab = Vocab(scores)
enc = Encoder(vocab)

# Test 1: special token IDs are fixed and come first
assert vocab.pad_id == 0
assert vocab.bos_id == 1
assert vocab.eos_id == 2
assert vocab.unk_id == 3
assert vocab.user_id == 4
assert vocab.assistant_id == 5
assert len(vocab) == len(SPECIAL_TOKENS) + len(scores)
# hằng số cấp module dùng được mà không cần instance
assert (PAD_ID, EOS_ID) == (0, 2)
assert vocab.pad_id == PAD_ID and vocab.eos_id == EOS_ID
assert SPECIAL_TOKEN_IDS == set(range(len(SPECIAL_TOKENS)))
print("OK: special token IDs")

# Test 2: ID assignment survives the input dict being reordered. Dict order is
# not stable across tokenizer runs, and a shift here would silently invalidate
# every checkpoint trained against the old mapping.
shuffled = dict(sorted(scores.items(), key=lambda kv: kv[0]))
assert Vocab(shuffled).token_to_id == vocab.token_to_id
assert Vocab(scores).id_to_token == vocab.id_to_token
print("OK: IDs reproducible regardless of input order")

# Test 2b: special tokens never leak into the segmentation scores
assert not (set(SPECIAL_TOKENS) & set(vocab.token_scores))
assert Vocab({**scores, "<PAD>": -1.0}).token_to_id == vocab.token_to_id
print("OK: special tokens kept out of token_scores")

# Test 3: round-trip on text the tokenizer was trained on
text = "hello world"
ids = enc.encode(text)
assert all(isinstance(i, int) for i in ids)
assert enc.decode(ids) == text, f"round-trip: {enc.decode(ids)!r} != {text!r}"
print("OK: encode/decode round-trip")

# Test 4: BOS/EOS
ids = enc.encode(text, add_bos=True, add_eos=True)
assert ids[0] == vocab.bos_id and ids[-1] == vocab.eos_id
assert enc.decode(ids) == text  # specials stripped by default
assert vocab.is_special(vocab.bos_id) and not vocab.is_special(ids[1])
print("OK: BOS/EOS")

# Test 5: out-of-vocab characters fall back to UNK, never crash
ids = enc.encode("日本語 ✨")
assert vocab.unk_id in ids
print("OK: UNK fallback")

# Test 6: sampling produces valid IDs and stays decodable
ids = enc.encode(text, sample=True)
assert all(0 <= i < len(vocab) for i in ids)
assert enc.decode(ids) == text
print("OK: subword sampling")

# Test 7: chat template
ids = enc.encode_chat("hello", "world")
assert ids[0] == vocab.user_id
assert vocab.assistant_id in ids
assert ids[-1] == vocab.eos_id
prompt = enc.encode_chat("hello")
assert prompt[-1] == vocab.assistant_id  # generation prompt stops here
print("OK: chat template")

# Test 8: decode can render specials when asked
rendered = enc.decode([vocab.user_id] + enc.encode("hello"), skip_special=False)
assert "<|user|>" in rendered
print("OK: decode with specials")

print("\nAll tests passed.")
