"""
scripts/train_tokenizer.py — Train the BPE tokenizer on the processed corpus.

Reads the pre-training corpus produced by collect_data.py and trains a BPE
tokenizer, saving vocab and merge artifacts to disk.

Usage:
    python scripts/train_tokenizer.py --corpus-path data/processed --output-dir tokenizer/artifacts
"""

import argparse

from tokenizer.trainer import TokenizerTrainer

# TODO: Add support for sentencepiece tokenizer as an alternative backend
# TODO: Add --vocab-size and --special-tokens CLI arguments
# TODO: Log tokenizer statistics (coverage, fertility) after training


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer for VelaLM.")
    parser.add_argument(
        "--corpus-path",
        type=str,
        default="data/processed",
        help="Path to the processed text corpus (file or directory of shards).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="tokenizer/artifacts",
        help="Directory to save tokenizer artifacts.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32_000,
        help="Target vocabulary size.",
    )
    # TODO: Add --special-tokens argument (comma-separated list)
    return parser.parse_args()


def main() -> None:
    """
    Entry point: parse args, instantiate TokenizerTrainer, and run training.

    TODO: Validate that corpus path exists before starting.
    TODO: Print vocabulary size and sample encodings after training.
    """
    args = parse_args()

    trainer = TokenizerTrainer(
        vocab_size=args.vocab_size,
        corpus_path=args.corpus_path,
        output_dir=args.output_dir,
    )

    print(f"Training tokenizer with vocab_size={args.vocab_size} ...")
    print(f"Corpus path : {args.corpus_path}")
    print(f"Output dir  : {args.output_dir}")

    trainer.run()

    print("Tokenizer training complete.")


if __name__ == "__main__":
    main()
