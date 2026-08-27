"""
dataset.py — Pre-training DataLoader.

Provides a PyTorch Dataset and DataLoader for language model pre-training.
Documents are tokenized once, concatenated into a single flat token stream, and
served as fixed-length windows over that stream.
"""

import array
import hashlib
import json
import os
import time
from typing import Iterator, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from data.encoder import Encoder

# TODO: Add sequence packing to minimize padding waste
# TODO: Support multi-file shards with shuffle across shards
# TODO: Integrate with HuggingFace `datasets` library for arrow-format support

TEXT_SUFFIXES = (".txt", ".jsonl")


def resolve_shards(data_path: str) -> List[str]:
    """
    Resolve a corpus path to the list of shard files it refers to.

    Args:
        data_path: Path to a corpus file or a directory of shards.

    Returns:
        Shard paths in sorted order, so a directory reads reproducibly.

    Raises:
        FileNotFoundError: If the path does not exist, or a directory holds no
            `.txt` or `.jsonl` shards.
    """
    if os.path.isdir(data_path):
        paths = sorted(
            os.path.join(data_path, name)
            for name in os.listdir(data_path)
            if name.endswith(TEXT_SUFFIXES)
        )
        if not paths:
            raise FileNotFoundError(f"No .txt or .jsonl shards found in {data_path}")
        return paths
    if os.path.isfile(data_path):
        return [data_path]
    raise FileNotFoundError(f"Corpus path does not exist: {data_path}")


def stream_documents(data_path: str) -> Iterator[str]:
    """
    Yield documents one at a time from a corpus file or shard directory.

    Supports `.txt` (one document per line) and `.jsonl` (one JSON object per
    line with a "text" field). Streaming rather than returning a list keeps a
    multi-GB corpus off the heap: at v0.3 scale the list form held roughly
    10GB of Python strings before a single token was produced.

    Args:
        data_path: Path to a corpus file or a directory of shards.

    Yields:
        Document strings, in shard order.

    Raises:
        ValueError: If a `.jsonl` line is not valid JSON.
    """
    for path in resolve_shards(data_path):
        is_jsonl = path.endswith(".jsonl")
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                if is_jsonl:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_no} is not valid JSON") from exc
                    text = record.get("text", "")
                    if text:
                        yield text
                else:
                    yield line


def count_documents(data_path: str) -> int:
    """
    Count lines across a corpus's shards, as a denominator for progress.

    Reads in binary chunks rather than decoding, so a multi-GB corpus counts in
    seconds. This is an upper bound on the document count: blank lines and
    JSONL records with no "text" field are skipped during the real pass.

    Args:
        data_path: Path to a corpus file or a directory of shards.

    Returns:
        Number of newline-terminated lines across all shards.
    """
    total = 0
    for path in resolve_shards(data_path):
        with open(path, "rb") as f:
            while True:
                chunk = f.read(8 << 20)
                if not chunk:
                    break
                total += chunk.count(b"\n")
    return total


def iter_documents(data_path: str) -> List[str]:
    """
    Read every document from a corpus file or a directory of shards.

    Materialises the whole corpus in memory. Prefer `stream_documents` for
    anything large; this stays for callers that genuinely need a list.

    Args:
        data_path: Path to a corpus file or a directory of shards.

    Returns:
        List of document strings.
    """
    return list(stream_documents(data_path))


class PretrainingDataset(Dataset):
    """
    PyTorch Dataset for autoregressive language model pre-training.

    Returns (input_ids, labels) pairs where `labels` is a *copy of input_ids,
    not shifted*. VelaLM.forward does the next-token shift itself, so shifting
    here as well would train the model to predict two tokens ahead.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: Encoder,
        seq_len: int = 2048,
        stride: Optional[int] = None,
        add_eos_between_docs: bool = True,
        cache_dir: Optional[str] = "data/.token_cache",
    ):
        """
        Initialize the pre-training dataset.

        Args:
            data_path: Path to the corpus file or shard directory.
            tokenizer: Encoder instance (see data/encoder.py).
            seq_len: Maximum sequence length (context window).
            stride: Sliding window stride; defaults to seq_len (no overlap).
            add_eos_between_docs: Emit EOS at each document boundary so the
                model learns where documents end.
            cache_dir: Where to keep the tokenised stream so later runs skip
                re-encoding the corpus. None disables caching.
        """
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 to form a next-token pair")

        self.data_path = data_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.add_eos_between_docs = add_eos_between_docs
        self.cache_dir = cache_dir

        self.tokens: torch.Tensor = torch.empty(0, dtype=torch.int32)
        self._load()

    def _cache_key(self) -> str:
        """
        Fingerprint of everything that changes the token stream.

        Covers the corpus files' size and mtime, the vocabulary, and the flags
        that affect encoding. A stale cache silently training on the wrong
        tokens would be far worse than re-encoding, so anything that could
        change the output goes into the key.
        """
        parts = [
            os.path.abspath(self.data_path),
            str(self.add_eos_between_docs),
            str(len(self.tokenizer.vocab)),
        ]

        for path in resolve_shards(self.data_path):
            stat = os.stat(path)
            parts.append(f"{path}:{stat.st_size}:{int(stat.st_mtime)}")

        # The vocabulary itself, not just its size: retraining the tokenizer to
        # the same size produces different IDs for the same text.
        digest = hashlib.sha256()
        for token, token_id in sorted(self.tokenizer.vocab.token_to_id.items()):
            digest.update(f"{token}\t{token_id}\n".encode("utf-8"))
        parts.append(digest.hexdigest()[:16])

        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]

    def _load(self) -> None:
        """
        Tokenize the corpus into one flat token stream.

        Windows are cut from this stream on access rather than materialised
        here, so overlapping strides cost no extra memory.
        """
        cache_path = None
        if self.cache_dir:
            cache_path = os.path.join(self.cache_dir, f"{self._cache_key()}.pt")
            if os.path.isfile(cache_path):
                self.tokens = torch.load(cache_path, weights_only=True)
                print(f"[dataset] {self.tokens.numel():,} tokens from cache {cache_path}")
                return

        eos_id = self.tokenizer.vocab.eos_id
        total_docs = count_documents(self.data_path)
        print(f"[dataset] encoding ~{total_docs:,} documents ...", flush=True)

        # array("i") holds 4 bytes per token. A Python list holds a pointer
        # plus a boxed int for each one, roughly 36 bytes: at v0.3 scale that
        # is ~40GB of heap for the stream alone, on a 32GB machine.
        stream = array.array("i")
        if stream.itemsize != 4:
            raise RuntimeError(
                f"array('i') is {stream.itemsize} bytes here, expected 4; "
                "the token stream would not match torch.int32"
            )

        started = time.time()
        # Encoding a large corpus takes minutes and used to print nothing at
        # all, which is indistinguishable from a hang.
        report_every = max(1, total_docs // 20)
        i = 0

        for i, document in enumerate(stream_documents(self.data_path), start=1):
            ids = self.tokenizer.encode(document)
            if ids:
                stream.extend(ids)
                if self.add_eos_between_docs:
                    stream.append(eos_id)

            if i % report_every == 0:
                elapsed = time.time() - started
                rate = len(stream) / elapsed if elapsed else 0
                remaining = (total_docs - i) / (i / elapsed) if elapsed else 0
                print(
                    f"[dataset] {i:,}/~{total_docs:,} docs  "
                    f"{len(stream):,} tokens  {rate:,.0f} tok/s  "
                    f"~{remaining:.0f}s left",
                    flush=True,
                )

        elapsed = time.time() - started
        print(
            f"[dataset] encoded {i:,} docs into {len(stream):,} tokens "
            f"in {elapsed:.0f}s",
            flush=True,
        )

        # int32 halves the memory of the token stream; __getitem__ casts the
        # window it returns back to int64 for the embedding lookup. frombuffer
        # wraps the array in place rather than copying it, so peak memory stays
        # at one copy of the stream; `stream` must not be mutated after this.
        # frombuffer rejects a zero-length buffer, so an empty corpus keeps
        # the empty tensor the caller already expects.
        self.tokens = (
            torch.frombuffer(stream, dtype=torch.int32)
            if len(stream)
            else torch.empty(0, dtype=torch.int32)
        )

        if cache_path:
            os.makedirs(self.cache_dir, exist_ok=True)
            torch.save(self.tokens, cache_path)
            print(f"[dataset] cached to {cache_path}")

    def __len__(self) -> int:
        """Number of full windows that fit in the token stream."""
        if self.tokens.numel() < self.seq_len:
            return 0
        return 1 + (self.tokens.numel() - self.seq_len) // self.stride

    def __getitem__(self, idx: int) -> dict:
        """
        Return a training sample.

        Args:
            idx: Sample index.

        Returns:
            Dict with keys:
                'input_ids':      LongTensor of shape (seq_len,)
                'labels':         LongTensor of shape (seq_len,), a copy of input_ids.
                                  Do NOT shift here — the model shifts internally.
                'attention_mask': LongTensor of shape (seq_len,), all ones. Windows
                                  are always full, so pre-training never pads.
        """
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"index {idx} out of range for {len(self)} samples")

        start = idx * self.stride
        window = self.tokens[start : start + self.seq_len].long()

        return {
            "input_ids": window,
            "labels": window.clone(),
            "attention_mask": torch.ones(self.seq_len, dtype=torch.long),
        }


def build_pretraining_dataloader(
    data_path: str,
    tokenizer: Encoder,
    seq_len: int = 2048,
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle: bool = True,
    stride: Optional[int] = None,
    drop_last: bool = False,
    cache_dir: Optional[str] = "data/.token_cache",
) -> DataLoader:
    """
    Build a DataLoader for pre-training.

    Args:
        data_path: Path to corpus file or shard directory.
        tokenizer: Encoder instance.
        seq_len: Sequence length.
        batch_size: Batch size.
        num_workers: Number of DataLoader worker processes.
        shuffle: Whether to shuffle samples.
        stride: Sliding window stride; defaults to seq_len (no overlap).
        drop_last: Drop a final short batch.
        cache_dir: Where to keep the tokenised stream; None disables caching.

    Returns:
        Configured DataLoader instance.

    TODO: Add a distributed sampler for multi-GPU training.
    """
    dataset = PretrainingDataset(
        data_path, tokenizer, seq_len=seq_len, stride=stride, cache_dir=cache_dir
    )

    if len(dataset) == 0:
        raise ValueError(
            f"{data_path} produced fewer than seq_len={seq_len} tokens; "
            "use a shorter seq_len or a larger corpus"
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )
