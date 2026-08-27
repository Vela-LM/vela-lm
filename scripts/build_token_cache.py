"""
scripts/build_token_cache.py — Tokenise a corpus into its cache ahead of time.

PretrainingDataset builds this cache the first time it sees a corpus, but at
v0.3 scale encoding runs for tens of minutes. Doing it inside the training run
leaves the GPU idle for that whole stretch and makes the run look like it hung
before step 1. Building it as its own step lets the encode overlap with
something else, and turns a slow encode into visible progress.

The cache key ignores seq_len and batch size, so a cache built here is reused
by any run that shares the corpus and tokenizer.

Usage:
    python -m scripts.build_token_cache --config configs/v0.3-vi.json
"""

import argparse
import os
import time

from data.dataset import PretrainingDataset
from data.encoder import Encoder
from training.config import build_configs


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Pre-build the token cache for a corpus.")
    parser.add_argument("--config", type=str, required=True, help="Path to the run's JSON config.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val"],
        help="Which splits to encode (default: both).",
    )
    return parser.parse_args()


def main() -> None:
    """Encode each configured split so training can start from cache."""
    args = parse_args()
    _, train_cfg, data_cfg = build_configs(args.config)

    encoder = Encoder.from_file(data_cfg.tokenizer_path)
    print(f"[cache] tokenizer {data_cfg.tokenizer_path}, {len(encoder.vocab):,} tokens")

    targets = []
    if "train" in args.splits:
        targets.append(("train", data_cfg.train_data_path))
    if "val" in args.splits and data_cfg.val_data_path:
        targets.append(("val", data_cfg.val_data_path))

    for name, path in targets:
        if not os.path.exists(path):
            print(f"[cache] {name}: {path} does not exist, skipping")
            continue
        print(f"\n[cache] === {name}: {path} ===", flush=True)
        started = time.time()
        # Constructing the dataset is what encodes and writes the cache.
        dataset = PretrainingDataset(path, encoder, seq_len=train_cfg.seq_len)
        elapsed = time.time() - started
        n_tokens = dataset.tokens.numel()
        print(
            f"[cache] {name}: {n_tokens:,} tokens, {len(dataset):,} windows "
            f"of {train_cfg.seq_len}, {elapsed:.0f}s",
            flush=True,
        )

    print("\n[cache] done")


if __name__ == "__main__":
    main()
