"""
scripts/prepare_data.py — Build a training corpus from a public dataset.

Phase 0.5 in the roadmap builds a corpus by crawling. That is the path to the
10GB+ that v1.0 needs, but v0.1 only needs a few hundred MB and the sources the
README already lists are downloadable, so this gets pre-training unblocked
without waiting on the crawler.

Writes one document per line into data/processed/train and data/processed/val,
which is the format data.dataset.iter_documents reads.

Usage:
    python -m scripts.prepare_data --source wikitext-2
    python -m scripts.prepare_data --source wikipedia-vi --limit-mb 500
    python -m scripts.prepare_data --hf-dataset <id> --hf-config <cfg>
"""

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from typing import Iterator, Optional

# TODO: Add a --shard-size flag once corpora get large enough to want sharding
# TODO: Support mixing several sources with sampling weights

# Presets for the sources the README lists. Dataset IDs on the Hub do get moved,
# so --hf-dataset stays available as an escape hatch.
SOURCES = {
    "wikitext-2": {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "train",
        "text_field": "text",
        "note": "English, ~13MB. Small enough to check the pipeline end to end.",
    },
    "wikipedia-vi": {
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.vi",
        "split": "train",
        "text_field": "text",
        "note": "Vietnamese Wikipedia, ~1GB. The recommended first real corpus.",
    },
    "bactrian-vi": {
        # Loaded from the raw file rather than the repo's loading script:
        # datasets 4.0 dropped script support, and MBZUAI/Bactrian-X still
        # ships Bactrian-X.py.
        "dataset": "json",
        "config": None,
        "data_files": "hf://datasets/MBZUAI/Bactrian-X/data/vi.json.gz",
        "split": "train",
        "text_field": "output",
        "sft": True,
        "note": "Vietnamese instruction pairs for Phase 6 SFT. Writes JSONL.",
    },
    "alpaca-en": {
        "dataset": "tatsu-lab/alpaca",
        "config": None,
        "split": "train",
        "text_field": "output",
        "sft": True,
        "note": "52K English instruction pairs. Writes JSONL.",
    },
    "wikipedia-en": {
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.en",
        "split": "train",
        "text_field": "text",
        "note": "English Wikipedia, very large. Use --limit-mb.",
    },
    "fineweb-vi": {
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "vie_Latn",
        "split": "train",
        "text_field": "text",
        "note": "Vietnamese web crawl, filtered and deduped. Tens of GB; use --limit-mb.",
    },
    "fineweb-edu": {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "note": "English, education-filtered web text. ~10B tokens; use --limit-mb.",
    },
}

# Wikipedia section headings and the leftover markup that survives extraction.
HEADING = re.compile(r"^=+\s*.*?\s*=+$")
MULTISPACE = re.compile(r"\s+")


def clean_document(text: str) -> str:
    """
    Normalise one document into the single line the corpus format expects.

    Args:
        text: Raw document text.

    Returns:
        Cleaned single-line text, or "" if nothing usable is left.
    """
    # NFC first: Vietnamese diacritics have both composed and decomposed forms,
    # and the tokenizer would otherwise treat them as different characters.
    text = unicodedata.normalize("NFC", text)

    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or HEADING.match(line):
            continue
        lines.append(line)

    return MULTISPACE.sub(" ", " ".join(lines)).strip()


def iter_clean_documents(
    dataset,
    text_field: str,
    min_chars: int,
    limit_bytes: Optional[int],
) -> Iterator[str]:
    """
    Clean, filter and deduplicate documents, stopping at the byte budget.

    Args:
        dataset: An iterable of records (a streaming HF dataset).
        text_field: Which field holds the text.
        min_chars: Drop documents shorter than this after cleaning.
        limit_bytes: Stop once this many UTF-8 bytes have been emitted.

    Yields:
        Cleaned document strings.
    """
    # Exact dedup only. Near-duplicate detection lives in crawl/dedup.py, which
    # is Phase 0.5 work; public dumps are already fairly clean.
    seen: set[str] = set()
    emitted = 0
    skipped_short = 0
    skipped_dupe = 0

    for record in dataset:
        text = clean_document(record.get(text_field) or "")
        if len(text) < min_chars:
            skipped_short += 1
            continue

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            skipped_dupe += 1
            continue
        seen.add(digest)

        yield text

        emitted += len(text.encode("utf-8")) + 1
        if limit_bytes and emitted >= limit_bytes:
            break

    print(f"  kept {len(seen):,} documents, {emitted / 1e6:.1f} MB")
    print(f"  skipped {skipped_short:,} too short, {skipped_dupe:,} duplicates")


def write_sft(dataset, args, text_field: str) -> None:
    """
    Write instruction/response pairs as JSONL for data.sft_dataset.

    Unlike the pre-training path this keeps the fields separate: SFTDataset has
    to know where the instruction ends and the response begins in order to mask
    the prompt, and that boundary cannot be recovered once they are joined.

    Args:
        dataset: Iterable of records.
        args: Parsed CLI arguments.
        text_field: Resolved field holding the response. Passed in rather than
            read off args, which still holds the un-resolved CLI default.
    """
    os.makedirs(args.output, exist_ok=True)
    train_path = os.path.join(args.output, "sft_train.jsonl")
    val_path = os.path.join(args.output, "sft_val.jsonl")

    every_n = max(2, round(1 / args.val_fraction))
    kept = n_train = n_val = skipped = 0
    seen: set[str] = set()

    with open(train_path, "w", encoding="utf-8") as train_f, open(
        val_path, "w", encoding="utf-8"
    ) as val_f:
        for record in dataset:
            instruction = clean_document(record.get("instruction") or "")
            response = clean_document(record.get(text_field) or "")
            extra = clean_document(record.get("input") or "")

            if not instruction or not response:
                skipped += 1
                continue

            digest = hashlib.sha256(f"{instruction}\x00{extra}".encode("utf-8")).hexdigest()
            if digest in seen:
                skipped += 1
                continue
            seen.add(digest)

            row = json.dumps(
                {"instruction": instruction, "input": extra, "output": response},
                ensure_ascii=False,
            )
            if kept % every_n == 0:
                val_f.write(row + "\n"); n_val += 1
            else:
                train_f.write(row + "\n"); n_train += 1
            kept += 1

    print(f"  kept {kept:,} pairs, skipped {skipped:,} empty or duplicate")
    if kept == 0:
        sys.exit(
            f"No usable pairs. Check the field names: --text-field is "
            f"'{text_field}', and the instruction comes from 'instruction'."
        )
    print()
    print(f"train : {train_path}  {n_train:,} pairs, {os.path.getsize(train_path)/1e6:.1f} MB")
    print(f"val   : {val_path}  {n_val:,} pairs, {os.path.getsize(val_path)/1e6:.1f} MB")
    print()
    print("Next:")
    print(f"  python -m scripts.finetune --checkpoint checkpoints/v0.1-vi/final.pt \\")
    print(f"      --sft-data {train_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Prepare a corpus for VelaLM.")
    parser.add_argument(
        "--source",
        choices=sorted(SOURCES),
        default=None,
        help="Preset source. " + " ".join(f"[{k}] {v['note']}" for k, v in SOURCES.items()),
    )
    parser.add_argument("--hf-dataset", type=str, default=None, help="Hub dataset id, instead of --source.")
    parser.add_argument("--hf-config", type=str, default=None, help="Hub dataset config name.")
    parser.add_argument(
        "--data-files",
        type=str,
        default=None,
        help="Load these files directly instead of the dataset's own loader, e.g. "
             "hf://datasets/<repo>/data/x.json.gz. Needed for datasets that still "
             "ship a loading script, which datasets 4.0 no longer runs.",
    )
    parser.add_argument("--split", type=str, default=None, help="Dataset split (default: the preset's).")
    parser.add_argument("--text-field", type=str, default=None, help="Field holding the text.")
    parser.add_argument(
        "--output", type=str, default="data/processed", help="Directory to write train/ and val/ into."
    )
    parser.add_argument(
        "--limit-mb", type=float, default=None, help="Stop after roughly this many MB of text."
    )
    parser.add_argument(
        "--name",
        type=str,
        default="corpus",
        help="Basename for the shard written into train/ and val/ (default: corpus). "
             "Give each source its own name to mix several into one directory; "
             "iter_documents reads a directory as all its shards.",
    )
    parser.add_argument(
        "--val-fraction", type=float, default=0.01, help="Fraction of documents held out for validation."
    )
    parser.add_argument(
        "--min-chars", type=int, default=200, help="Drop documents shorter than this after cleaning."
    )
    parser.add_argument(
        "--sft",
        action="store_true",
        help="Write instruction/response JSONL instead of one document per line.",
    )
    return parser.parse_args()


def main() -> None:
    """Download, clean and split a dataset into the corpus layout."""
    args = parse_args()

    if args.source:
        preset = SOURCES[args.source]
        dataset_id = args.hf_dataset or preset["dataset"]
        config = args.hf_config or preset["config"]
        split = args.split or preset["split"]
        text_field = args.text_field or preset["text_field"]
        is_sft = args.sft or preset.get("sft", False)
        data_files = args.data_files or preset.get("data_files")
    elif args.hf_dataset:
        dataset_id = args.hf_dataset
        config = args.hf_config
        split = args.split or "train"
        text_field = args.text_field or "text"
        is_sft = args.sft
        data_files = args.data_files
    else:
        sys.exit("Pass --source or --hf-dataset. See --help for the presets.")

    if not 0.0 < args.val_fraction < 0.5:
        sys.exit(f"--val-fraction must be between 0 and 0.5, got {args.val_fraction}")

    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("The `datasets` package is required: pip install datasets")

    source = data_files or f"{dataset_id} ({config})"
    print(f"Loading {source}, split={split} ...")
    # Streaming: Wikipedia does not fit in memory, and it lets --limit-mb stop
    # the download early rather than after everything has landed on disk.
    try:
        if data_files:
            dataset = load_dataset(dataset_id, data_files=data_files, split=split, streaming=True)
        else:
            dataset = load_dataset(dataset_id, config, split=split, streaming=True)
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" in str(exc):
            sys.exit(
                f"{dataset_id} still ships a loading script, which datasets "
                f"{__import__('datasets').__version__} will not run. Point "
                "--data-files at the raw file instead, e.g. "
                "hf://datasets/<repo>/data/<lang>.json.gz"
            )
        raise

    if is_sft:
        write_sft(dataset, args, text_field)
        return

    train_dir = os.path.join(args.output, "train")
    val_dir = os.path.join(args.output, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    train_path = os.path.join(train_dir, f"{args.name}.txt")
    val_path = os.path.join(val_dir, f"{args.name}.txt")

    limit_bytes = int(args.limit_mb * 1e6) if args.limit_mb else None
    # Deterministic split: every Nth document goes to validation. No shuffling,
    # so re-running on the same dump reproduces the same split exactly.
    every_n = max(2, round(1 / args.val_fraction))

    n_train = n_val = 0
    print("Cleaning and writing ...")
    with open(train_path, "w", encoding="utf-8") as train_f, open(
        val_path, "w", encoding="utf-8"
    ) as val_f:
        for i, doc in enumerate(
            iter_clean_documents(dataset, text_field, args.min_chars, limit_bytes)
        ):
            if i % every_n == 0:
                val_f.write(doc + "\n")
                n_val += 1
            else:
                train_f.write(doc + "\n")
                n_train += 1

    print()
    print(f"train : {train_path}  {n_train:,} documents, {os.path.getsize(train_path)/1e6:.1f} MB")
    print(f"val   : {val_path}  {n_val:,} documents, {os.path.getsize(val_path)/1e6:.1f} MB")

    if n_train == 0:
        sys.exit("No documents survived filtering; try lowering --min-chars.")

    print()
    print("Next:")
    print(f"  python -m scripts.train_tokenizer --corpus {train_path} --vocab-size 8000 \\")
    print("      --output tokenizer/artifacts/vocab.json")
    print("  python -m scripts.train_model --config configs/v0.1.json")


if __name__ == "__main__":
    main()
