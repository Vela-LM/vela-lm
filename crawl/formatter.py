"""
formatter.py — Format cleaned text into per-document output files.

Converts cleaned text into a consistent output format (plain text, JSONL, etc.)
suitable for downstream tokenization and training pipelines.
"""

import json
import os
from typing import Iterator, Optional

# TODO: Add JSONL output format with metadata fields (url, date, source)
# TODO: Support sharding output into fixed-size chunk files
# TODO: Add document length filtering (min/max tokens or characters)


class DocumentFormatter:
    """Formats and writes cleaned documents to output files."""

    def __init__(self, output_dir: str, format: str = "jsonl"):
        """
        Initialize the formatter.

        Args:
            output_dir: Directory where output files will be written.
            format: Output format — 'jsonl' or 'txt'.
        """
        self.output_dir = output_dir
        self.format = format
        os.makedirs(output_dir, exist_ok=True)

    def format_document(self, text: str, metadata: Optional[dict] = None) -> str:
        """
        Serialize a single document to the target format string.

        Args:
            text: Cleaned document text.
            metadata: Optional metadata dict (url, source, timestamp, etc.).

        Returns:
            Formatted string ready to be written to disk.

        TODO: Validate text is non-empty before formatting.
        TODO: Add a unique document ID field.
        """
        # TODO: Implement
        raise NotImplementedError

    def write_documents(self, documents: Iterator[dict], shard_size: int = 10_000) -> None:
        """
        Write an iterable of document dicts to sharded output files.

        Args:
            documents: Iterator of dicts with 'text' and optional 'metadata'.
            shard_size: Number of documents per output shard file.

        TODO: Compress shards with gzip for storage efficiency.
        TODO: Log total document and token counts after writing.
        """
        # TODO: Implement
        raise NotImplementedError

    def estimate_token_count(self, text: str, chars_per_token: float = 4.0) -> int:
        """
        Rough estimate of token count from character count.

        Args:
            text: Input text.
            chars_per_token: Average characters per token (default ~4 for English).

        Returns:
            Estimated token count as an integer.
        """
        # TODO: Replace with actual tokenizer call once tokenizer module is ready
        return max(1, int(len(text) / chars_per_token))
