from tokenizer.sampler import get_all_paths
from tokenizer.sampler import sample_segment
vocab = {
    "▁hello": -2.0,
    "▁hel":   -2.5,
    "▁he":    -3.0,
    "lo":     -1.8,
    "llo":    -2.3,
    "o":      -2.0,
    "l":      -1.5,
}


print("alpha=0.1 (gần uniform, rất random):")
results = {}
for _ in range(10):
    tokens = sample_segment("▁hello", vocab, alpha=0.1)
    key = str(tokens)
    results[key] = results.get(key, 0) + 1
for tokens, count in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {count}x {tokens}")

print("\nalpha=1.0 (theo đúng phân phối của model):")
results = {}
for _ in range(10):
    tokens = sample_segment("▁hello", vocab, alpha=1.0)
    key = str(tokens)
    results[key] = results.get(key, 0) + 1
for tokens, count in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {count}x {tokens}")

print("\nalpha=5.0 (gần Viterbi):")
results = {}
for _ in range(20):
    tokens = sample_segment("▁hello", vocab, alpha=5.0)
    key = str(tokens)
    results[key] = results.get(key, 0) + 1
for tokens, count in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {count}x {tokens}")