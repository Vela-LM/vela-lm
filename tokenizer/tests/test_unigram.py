from tokenizer.unigram import build_seed_vocab, viterbi_segment, compute_loss, em_step, prune_vocab, train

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

# Test 6: seed_size chặn RAM mà không đổi kết quả trên corpus nhỏ
import random  # noqa: E402

random.seed(0)
alphabet = "aăâbcdđeêghiklmnoôơpqrstuưvxy"
many = {}
while len(many) < 3000:
    many["▁" + "".join(random.choice(alphabet) for _ in range(random.randint(3, 12)))] = 10

small = {"▁hello": 3, "▁world": 2}
assert build_seed_vocab(small) == build_seed_vocab(small, seed_size=10**9)
print("OK: corpus nhỏ không bị seed_size làm đổi kết quả")

capped = build_seed_vocab(many, seed_size=2_000)
uncapped = build_seed_vocab(many, seed_size=10**9)
assert len(uncapped) > 20_000, len(uncapped)
assert len(capped) <= 2_000 + sum(1 for t in capped if len(t) == 1)
assert all(len(t) == 1 for t in uncapped if t not in capped) or len(capped) < len(uncapped)
# single char luôn sống sót vì fallback của Viterbi dựa vào chúng
assert {t for t in uncapped if len(t) == 1} <= set(capped)
print(f"OK: seed_size chặn vocab ({len(uncapped):,} -> {len(capped):,}), single char được giữ")

print("\nAll tests passed.")