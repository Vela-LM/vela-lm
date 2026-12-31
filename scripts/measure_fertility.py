"""
scripts/measure_fertility.py — Measure tokenizer fertility on the v0.3 corpus.

Reservoir-samples K documents from the train shards, encodes them with the
v0.3 tokenizer, and reports tokens/word and characters/token. Used to decide
whether retraining the tokenizer at a larger vocabulary is worth the
re-encode cost for the next model size.

Usage:
    python -m scripts.measure_fertility --data-path data/processed-v03/train \
        --tokenizer tokenizer/artifacts/vocab-vi.json --sample 3000000
"""

import argparse
import random
import time

from data.dataset import resolve_shards
from data.encoder import Encoder


def reservoir_sample(paths, k, seed):
    """Yield k uniformly sampled lines from the corpus without holding it all."""
    rng = random.Random(seed)
    reservoir = []
    n = 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                n += 1
                if len(reservoir) < k:
                    reservoir.append(line)
                else:
                    j = rng.randrange(n)
                    if j < k:
                        reservoir[j] = line
    return reservoir, n


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure tokenizer fertility.")
    parser.add_argument("--data-path", type=str, default="data/processed-v03/train")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/artifacts/vocab-vi.json")
    parser.add_argument("--sample", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    encoder = Encoder.from_file(args.tokenizer)
    paths = resolve_shards(args.data_path)
    print(f"[fert] sampling {args.sample:,} docs from {len(paths)} shards ...", flush=True)

    started = time.time()
    sample, total_docs = reservoir_sample(paths, args.sample, args.seed)
    print(f"[fert] read {total_docs:,} docs, kept {len(sample):,} in {time.time()-started:.0f}s", flush=True)

    n_tokens = 0
    n_words = 0
    n_chars = 0
    started = time.time()
    report_every = max(1, len(sample) // 10)
    for i, doc in enumerate(sample, start=1):
        ids = encoder.encode(doc)
        n_tokens += len(ids)
        n_words += len(doc.split())
        n_chars += len(doc)
        if i % report_every == 0:
            elapsed = time.time() - started
            print(
                f"[fert] {i:,}/{len(sample):,} docs  {n_tokens:,} tokens  "
                f"{n_tokens/elapsed:,.0f} tok/s",
                flush=True,
            )

    elapsed = time.time() - started
    print(f"\n[fert] {len(sample):,} docs -> {n_tokens:,} tokens in {elapsed:.0f}s")
    print(f"[fert] fertility  : {n_tokens/n_words:.4f} tokens/whitespace-word")
    print(f"[fert] compression: {n_chars/n_tokens:.3f} chars/token ({n_chars:,} chars)")
    print(f"[fert] extrapolated to full corpus ({total_docs:,} docs): "
          f"~{int(n_tokens * total_docs / len(sample) / 1e9 * 10) / 10:.2f}B tokens")


if __name__ == "__main__":
    main()
