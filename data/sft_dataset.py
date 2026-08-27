"""
sft_dataset.py — Instruction fine-tuning (SFT) DataLoader.

Provides a PyTorch Dataset and DataLoader for supervised fine-tuning on
(instruction, response) pairs, formatted with the special-token chat template
and masked so that only the response contributes to the loss.
"""

import json
import os
from typing import List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from data.encoder import Encoder

# TODO: Add multi-turn conversation support
# TODO: Implement dynamic batching / padding to max length in batch

IGNORE_INDEX = -100


def read_pairs(
    data_path: str,
    instruction_field: str = "instruction",
    response_field: str = "output",
    input_field: Optional[str] = "input",
) -> List[dict]:
    """
    Read instruction/response pairs from a JSONL file.

    Args:
        data_path: Path to the JSONL file.
        instruction_field: Field holding the instruction.
        response_field: Field holding the response.
        input_field: Optional field with extra context, appended to the
            instruction when present. Bactrian-X and Alpaca both use it, and it
            is empty for most rows.

    Returns:
        List of {"instruction": str, "response": str} dicts.
    """
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"SFT data not found: {data_path}")

    pairs = []
    with open(data_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{data_path}:{line_no} is not valid JSON") from exc

            instruction = (record.get(instruction_field) or "").strip()
            response = (record.get(response_field) or "").strip()
            if not instruction or not response:
                continue

            extra = (record.get(input_field) or "").strip() if input_field else ""
            if extra:
                instruction = f"{instruction}\n{extra}"

            pairs.append({"instruction": instruction, "response": response})
    return pairs


class SFTDataset(Dataset):
    """
    PyTorch Dataset for supervised fine-tuning on instruction-response pairs.

    Only response tokens contribute to the loss; instruction tokens are masked.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: Encoder,
        seq_len: int = 2048,
        instruction_field: str = "instruction",
        response_field: str = "output",
        input_field: Optional[str] = "input",
    ):
        """
        Initialize the SFT dataset.

        Args:
            data_path: Path to a JSONL file of instruction/response pairs.
            tokenizer: Encoder instance (see data/encoder.py).
            seq_len: Maximum sequence length; longer samples are dropped.
            instruction_field: JSON field holding the instruction.
            response_field: JSON field holding the response.
            input_field: Optional JSON field appended to the instruction.

        The prompt uses the special-token template from Encoder.encode_chat:

            <|user|> {instruction} <|assistant|> {response} <EOS>

        rather than a text template like Alpaca's "### Instruction:". The
        special tokens have reserved IDs, so nothing in the corpus can collide
        with them, and they cost one token each instead of a dozen.
        """
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len

        self.samples: List[dict] = []
        self._load(read_pairs(data_path, instruction_field, response_field, input_field))

    def _load(self, pairs: List[dict]) -> None:
        """
        Tokenize each pair and build the loss mask.

        Prompt and response are encoded separately: the boundary between them
        is what decides which positions are masked, and it cannot be recovered
        from the concatenated text.
        """
        vocab = self.tokenizer.vocab
        too_long = 0

        for pair in pairs:
            prompt_ids = self.tokenizer.encode_chat(pair["instruction"])
            response_ids = self.tokenizer.encode(pair["response"]) + [vocab.eos_id]

            if len(prompt_ids) + len(response_ids) > self.seq_len:
                # Truncating a response mid-sentence teaches the model to stop
                # mid-sentence, so drop the pair instead.
                too_long += 1
                continue

            self.samples.append({"prompt": prompt_ids, "response": response_ids})

        print(f"[sft] {len(self.samples):,} pairs, dropped {too_long:,} over seq_len={self.seq_len}")

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """
        Return a training sample with loss mask applied.

        Args:
            idx: Sample index.

        Returns:
            Dict with keys:
                'input_ids':      LongTensor of shape (seq_len,)
                'labels':         LongTensor of shape (seq_len,), a copy of input_ids
                                  with IGNORE_INDEX over the prompt and the padding.
                                  Not shifted — the model shifts internally.
                'attention_mask': LongTensor of shape (seq_len,), 0 on padding.
        """
        sample = self.samples[idx]
        prompt, response = sample["prompt"], sample["response"]

        ids = prompt + response
        pad_len = self.seq_len - len(ids)
        pad_id = self.tokenizer.vocab.pad_id

        input_ids = ids + [pad_id] * pad_len
        # Masking the prompt is the whole point: the model should learn to
        # produce the answer, not to reproduce the question it was given.
        labels = [IGNORE_INDEX] * len(prompt) + response + [IGNORE_INDEX] * pad_len
        attention_mask = [1] * len(ids) + [0] * pad_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def build_sft_dataloader(
    data_path: str,
    tokenizer: Encoder,
    seq_len: int = 2048,
    batch_size: int = 4,
    num_workers: int = 2,
    shuffle: bool = True,
    **dataset_kwargs,
) -> DataLoader:
    """
    Build a DataLoader for supervised fine-tuning.

    Args:
        data_path: Path to the SFT JSONL file.
        tokenizer: Encoder instance.
        seq_len: Maximum sequence length.
        batch_size: Batch size.
        num_workers: Number of DataLoader worker processes.
        shuffle: Whether to shuffle the dataset.
        **dataset_kwargs: Field names passed through to SFTDataset.

    Returns:
        Configured DataLoader instance.
    """
    dataset = SFTDataset(data_path, tokenizer, seq_len=seq_len, **dataset_kwargs)

    if len(dataset) == 0:
        raise ValueError(f"{data_path} yielded no usable pairs at seq_len={seq_len}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
