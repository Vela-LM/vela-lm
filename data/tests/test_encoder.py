from tokenizer.trainer import UnigramTrainer
from tokenizer.unigram import train

from data.encoder import Encoder
from data.vocab import SPECIAL_TOKENS, Vocab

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
print("OK: special token IDs")

# Test 2: ID assignment is deterministic across rebuilds
assert Vocab(scores).id_to_token == vocab.id_to_token
print("OK: deterministic IDs")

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
assert vocab.bos_id in [vocab.token_to_id[t] for t in SPECIAL_TOKENS]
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
