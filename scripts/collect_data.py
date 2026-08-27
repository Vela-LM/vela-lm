"""
scripts/collect_data.py — Run the full data collection pipeline.

Orchestrates web crawling, HTML cleaning, deduplication, and formatting
to produce a clean text corpus ready for tokenizer training and pre-training.

Usage:
    python scripts/collect_data.py --seed-file data/seeds.txt --output-dir data/processed
"""

import argparse
import os

# TODO: Add logging to a structured log file
# TODO: Support resuming a partially completed crawl
# TODO: Add progress tracking with tqdm


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Collect and process web data for VelaLM.")
    parser.add_argument(
        "--seed-file",
        type=str,
        default="data/seeds.txt",
        help="Path to file containing seed URLs (one per line).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Directory to write cleaned and deduplicated text shards.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=100_000,
        help="Maximum number of pages to crawl.",
    )
    parser.add_argument(
        "--near-dedup",
        action="store_true",
        default=False,
        help="Enable near-duplicate detection (slower but more thorough).",
    )
    # TODO: Add --shard-size, --num-workers, --language arguments
    return parser.parse_args()


def load_seeds(seed_file: str) -> list:
    """
    Load seed URLs from a file.

    Args:
        seed_file: Path to the seed URL file.

    Returns:
        List of URL strings.

    TODO: Validate URLs and skip malformed entries.
    """
    with open(seed_file, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def run_pipeline(args: argparse.Namespace) -> None:
    """
    Execute the full data collection pipeline.

    Steps:
        1. Load seed URLs.
        2. Crawl pages.
        3. Clean HTML.
        4. Deduplicate (exact, optionally near).
        5. Format and write output shards.

    Args:
        args: Parsed CLI arguments.

    TODO: Implement each step using the crawl/ module classes.
    TODO: Track and log statistics (pages crawled, duplicates removed, tokens produced).
    """
    print(f"Loading seeds from {args.seed_file} ...")
    seeds = load_seeds(args.seed_file)
    print(f"Found {len(seeds)} seed URLs.")

    os.makedirs(args.output_dir, exist_ok=True)

    # TODO: Instantiate WebCrawler, HTMLCleaner, ExactDeduplicator, DocumentFormatter
    # TODO: Pipe data through each stage
    raise NotImplementedError("Pipeline not yet implemented")


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
