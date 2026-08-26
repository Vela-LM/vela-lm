import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from unigram import build_seed_vocab, viterbi_segment, compute_loss, em_step, prune_vocab, train

# Test 1: build_seed_vocab
vocab = build_seed_vocab({"▁hello": 3, "▁world": 2})
assert len(vocab) > 0
assert "▁hello" in vocab
assert "h" in vocab  # single char phải có
print("OK: build_seed_vocab")

# Test 2: viterbi_segment - token nguyên
vocab = {"▁good": -2.0, "▁go": -3.5, "od": -4.0, "o": -3.0, "d": -2.8}
tokens, score = viterbi_segment("▁good", vocab)
assert tokens == ["▁good"]
assert score == -2.0
print("OK: viterbi_segment - token nguyên")

# Test 3: viterbi_segment - phải cắt
vocab = {"▁go": -3.5, "od": -4.0, "o": -3.0, "d": -2.8}
tokens, score = viterbi_segment("▁good", vocab)
assert tokens == ["▁go", "od"]
print("OK: viterbi_segment - cắt nhỏ")

# Test 4: viterbi_segment - fallback
vocab = {"▁go": -3.5}
tokens, score = viterbi_segment("▁good", vocab)
assert score == float("-inf") or all(len(t) == 1 for t in tokens)
print("OK: viterbi_segment - fallback")

# Test 5: round-trip
word_freqs = {"▁hello": 1000, "▁world": 800, "▁help": 500}
final_vocab = train(word_freqs, vocab_size=12)
for word in word_freqs:
    tokens, _ = viterbi_segment(word, final_vocab)
    decoded = "".join(tokens).replace("▁", " ").strip()
    original = word.replace("▁", "")
    assert decoded == original, f"Round-trip fail: {word} -> {decoded}"
print("OK: round-trip")

print("\nAll tests passed.")