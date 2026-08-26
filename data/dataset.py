"""
dataset.py — Pre-training DataLoader.

Provides a PyTorch Dataset and DataLoader for language model pre-training,
supporting streaming from large sharded JSONL corpora with on-the-fly tokenization.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, List

from data.encoder import Encoder

# TODO: Implement streaming dataset to avoid loading full corpus into RAM
# TODO: Add sequence packing to minimize padding waste
# TODO: Support multi-file shards with shuffle across shards
# TODO: Integrate with HuggingFace `datasets` library for arrow-format support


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
    ):
        """
        Initialize the pre-training dataset.

        Args:
            data_path: Path to the JSONL corpus file or shard directory.
            tokenizer: Encoder instance (see data/encoder.py).
            seq_len: Maximum sequence length (context window).
            stride: Sliding window stride; defaults to seq_len (no overlap).

        TODO: Validate that the tokenizer has the required special tokens.
        """
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.samples: List[List[int]] = []
        # TODO: Call self._load() here once implemented
        raise NotImplementedError("PretrainingDataset._load() not yet implemented")

    def _load(self) -> None:
        """
        Load and tokenize the corpus into fixed-length chunks.

        TODO: Read documents, concatenate token IDs, then chunk into seq_len blocks.
        TODO: Optionally insert BOS/EOS tokens between documents.
        """
        # TODO: Implement
        raise NotImplementedError

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """
        Return a training sample.

        Args:
            idx: Sample index.

        Returns:
            Dict with keys:
                'input_ids': LongTensor of shape (seq_len,)
                'labels':    LongTensor of shape (seq_len,), a copy of input_ids.
                             Do NOT shift here — the model shifts internally.

        TODO: Mask padding tokens in labels with -100.
        """
        # TODO: Implement
        raise NotImplementedError


def build_pretraining_dataloader(
    data_path: str,
    tokenizer: Encoder,
    seq_len: int = 2048,
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle: bool = True,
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

    Returns:
        Configured DataLoader instance.

    TODO: Add a distributed sampler for multi-GPU training.
    """
    # TODO: Implement
    raise NotImplementedError
