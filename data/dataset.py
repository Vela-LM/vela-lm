"""
dataset.py — Pre-training DataLoader.

Provides a PyTorch Dataset and DataLoader for language model pre-training.
Documents are tokenized once, concatenated into a single flat token stream, and
served as fixed-length windows over that stream.
"""

import json
import os
from typing import List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from data.encoder import Encoder

# TODO: Implement streaming dataset to avoid loading full corpus into RAM
# TODO: Add sequence packing to minimize padding waste
# TODO: Support multi-file shards with shuffle across shards
# TODO: Integrate with HuggingFace `datasets` library for arrow-format support

TEXT_SUFFIXES = (".txt", ".jsonl")


def iter_documents(data_path: str) -> List[str]:
    """
    Read documents from a corpus file or a directory of shards.

    Supports `.txt` (one document per line) and `.jsonl` (one JSON object per
    line with a "text" field). A directory is read as all matching files inside
    it, in sorted order so the corpus is reproducible.

    Args:
        data_path: Path to a corpus file or a directory of shards.

    Returns:
        List of document strings.
    """
    if os.path.isdir(data_path):
        paths = sorted(
            os.path.join(data_path, name)
            for name in os.listdir(data_path)
            if name.endswith(TEXT_SUFFIXES)
        )
        if not paths:
            raise FileNotFoundError(f"No .txt or .jsonl shards found in {data_path}")
    elif os.path.isfile(data_path):
        paths = [data_path]
    else:
        raise FileNotFoundError(f"Corpus path does not exist: {data_path}")

    documents: List[str] = []
    for path in paths:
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
                        documents.append(text)
                else:
                    documents.append(line)
    return documents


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
        """
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 to form a next-token pair")

        self.data_path = data_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.add_eos_between_docs = add_eos_between_docs

        self.tokens: torch.Tensor = torch.empty(0, dtype=torch.int32)
        self._load()

    def _load(self) -> None:
        """
        Tokenize the corpus into one flat token stream.

        Windows are cut from this stream on access rather than materialised
        here, so overlapping strides cost no extra memory.
        """
        eos_id = self.tokenizer.vocab.eos_id

        stream: List[int] = []
        for document in iter_documents(self.data_path):
            ids = self.tokenizer.encode(document)
            if not ids:
                continue
            stream.extend(ids)
            if self.add_eos_between_docs:
                stream.append(eos_id)

        # int32 halves the memory of the token stream; __getitem__ casts the
        # window it returns back to int64 for the embedding lookup.
        self.tokens = torch.tensor(stream, dtype=torch.int32)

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

    Returns:
        Configured DataLoader instance.

    TODO: Add a distributed sampler for multi-GPU training.
    """
    dataset = PretrainingDataset(data_path, tokenizer, seq_len=seq_len, stride=stride)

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
