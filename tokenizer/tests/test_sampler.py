import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sampler import get_all_paths
from sampler import sample_segment
vocab = {
    "▁hello": -2.0,
    "▁hel":   -2.5,
    "▁he":    -3.0,
    "lo":     -1.8,
    "llo":    -2.3,
    "o":      -2.0,
    "l":      -1.5,
}


print("alpha=0.1 (gần Viterbi):")
results = {}
for _ in range(10):
    tokens = sample_segment("▁hello", vocab, alpha=0.1)
    key = str(tokens)
    results[key] = results.get(key, 0) + 1
for tokens, count in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {count}x {tokens}")

print("\nalpha=1.0 (random hơn):")
results = {}
for _ in range(10):
    tokens = sample_segment("▁hello", vocab, alpha=1.0)
    key = str(tokens)
    results[key] = results.get(key, 0) + 1
for tokens, count in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {count}x {tokens}")

    print("alpha=5.0 (rất random):")
results = {}
for _ in range(20):
    tokens = sample_segment("▁hello", vocab, alpha=5.0)
    key = str(tokens)
    results[key] = results.get(key, 0) + 1
for tokens, count in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {count}x {tokens}")