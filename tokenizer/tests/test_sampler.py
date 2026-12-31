import math
import random
import sys
import time
from collections import Counter

from tokenizer.sampler import get_all_paths, sample_segment
from tokenizer.unigram import build_seed_vocab

sys.stdout.reconfigure(encoding="utf-8")

vocab = build_seed_vocab({"▁hello": 100, "▁help": 60, "▁world": 40})


def exact_distribution(word: str, alpha: float) -> dict:
    """Phân phối chính xác, tính bằng cách liệt kê mọi path."""
    paths = get_all_paths(word, vocab)
    scores = [alpha * s for _, s in paths]
    shift = max(scores)
    weights = [math.exp(s - shift) for s in scores]
    total = sum(weights)
    return {tuple(p): w / total for (p, _), w in zip(paths, weights)}


def tvd(empirical: Counter, exact: dict, n: int) -> float:
    """Total-variation distance giữa tần suất thực nghiệm và phân phối đúng."""
    return 0.5 * sum(abs(empirical.get(k, 0) / n - v) for k, v in exact.items())


# Test 1: sampler nhanh phải khớp phân phối brute-force.
# So với đối chứng lấy mẫu thẳng từ phân phối đúng, để không nhầm nhiễu lấy
# mẫu thành sai thuật toán.
N = 60_000
for alpha in [0.1, 0.5, 1.0, 3.0]:
    exact = exact_distribution("▁hello", alpha)

    random.seed(0)
    observed = Counter(tuple(sample_segment("▁hello", vocab, alpha)) for _ in range(N))

    random.seed(1)
    keys, probs = list(exact), list(exact.values())
    control = Counter(random.choices(keys, weights=probs, k=N))

    d, d_control = tvd(observed, exact, N), tvd(control, exact, N)
    assert d < max(d_control * 3, 1e-3), f"alpha={alpha}: TVD {d:.4f} vs control {d_control:.4f}"
print("OK: phân phối khớp brute-force ở mọi alpha")

# Test 2: alpha đi đúng chiều của Kudo — nhỏ thì ngẫu nhiên, lớn thì về Viterbi
random.seed(0)
random_ish = len({tuple(sample_segment("▁hello", vocab, 0.1)) for _ in range(50)})
peaked = len({tuple(sample_segment("▁hello", vocab, 20.0)) for _ in range(50)})
assert random_ish > peaked, f"alpha nhỏ phải đa dạng hơn ({random_ish} vs {peaked})"
assert peaked == 1, "alpha lớn phải hội tụ về một segmentation"
print(f"OK: hướng của alpha (alpha=0.1 -> {random_ish} dạng, alpha=20 -> {peaked} dạng)")

# Test 3: mọi mẫu phải ghép lại đúng từ gốc
random.seed(0)
for _ in range(200):
    assert "".join(sample_segment("▁hello", vocab, 0.1)) == "▁hello"
print("OK: round-trip")

# Test 4: từ không có path hoàn chỉnh rơi về fallback của Viterbi
out = sample_segment("▁日本語", vocab, 0.1)
assert "".join(out) == "▁日本語"
print("OK: fallback cho ký tự ngoài vocab")

# Test 5: từ dài phải nhanh. Enumerate mọi path là 2^(n-1), nên bản cũ mất 9s
# ở 24 ký tự và treo ở 31; forward-backward là O(n^2).
long_words = ["▁" + "abcdefghij" * 3]
dense = build_seed_vocab({w: 100 for w in long_words})
start = time.time()
for _ in range(20):
    sample_segment(long_words[0], dense, 0.1)
elapsed = (time.time() - start) / 20
assert elapsed < 0.05, f"{len(long_words[0])} ký tự mất {elapsed*1000:.1f}ms"
print(f"OK: từ {len(long_words[0])} ký tự mất {elapsed*1000:.2f}ms/lần")

print("\nAll tests passed.")
