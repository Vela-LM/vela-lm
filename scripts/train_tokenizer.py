"""
scripts/train_tokenizer.py — Train the Unigram LM tokenizer on the processed corpus.

Reads the pre-training corpus produced by collect_data.py and trains a Unigram
LM tokenizer, saving the vocabulary (token -> log-prob) as JSON.

Usage:
    python scripts/train_tokenizer.py --corpus data/processed/corpus.txt \
                                      --vocab-size 8000 \
                                      --output tokenizer/artifacts/vocab.json
"""

import argparse
import os
import sys

from tokenizer.trainer import UnigramTrainer
from tokenizer.unigram import viterbi_segment

# TODO: Stream sharded corpora instead of a single file
# TODO: Log tokenizer statistics (coverage, fertility) after training
# TODO: Use a suffix array for the seed vocabulary, as SentencePiece does


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a Unigram LM tokenizer for VelaLM.")
    parser.add_argument(
        "--corpus",
        type=str,
        default="data/processed/corpus.txt",
        help="Path to the processed text corpus file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="tokenizer/artifacts/vocab.json",
        help="Path to write the trained vocabulary JSON.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=8_000,
        help="Target vocabulary size.",
    )
    parser.add_argument(
        "--seed-size",
        type=int,
        default=1_000_000,
        help="Cap on the seed substring vocabulary; bounds peak memory.",
    )
    parser.add_argument(
        "--max-word-length",
        type=int,
        default=32,
        help="Split whitespace runs longer than this (URLs, base64, code).",
    )
    parser.add_argument(
        "--character-coverage",
        type=float,
        default=0.9995,
        help="Fraction of character occurrences kept as base characters.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Processes to use (default: CPU count - 1).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point: parse args, train the tokenizer, and report a sample encoding."""
    # Sample encodings contain U+2581 (▁), which cp1252 consoles cannot print,
    # crashing the script after the vocab has already been saved.
    sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()

    if not os.path.isfile(args.corpus):
        sys.exit(f"Corpus file not found: {args.corpus}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print(f"Training tokenizer with vocab_size={args.vocab_size} ...")
    print(f"Corpus : {args.corpus}")
    print(f"Output : {args.output}")

    trainer = UnigramTrainer(
        vocab_size=args.vocab_size,
        seed_size=args.seed_size,
        max_word_length=args.max_word_length,
        character_coverage=args.character_coverage,
        n_workers=args.workers,
    )
    vocab = trainer.train_from_file(args.corpus, args.output)

    print("\nSample encodings:")
    for word in ["▁hello", "▁xin", "▁chào", "▁transformer"]:
        tokens, score = viterbi_segment(word, vocab)
        print(f"  {word:15} -> {tokens}  ({score:.4f})")

    print("\nTokenizer training complete.")


if __name__ == "__main__":
    main()
