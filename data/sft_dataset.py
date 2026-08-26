"""
sft_dataset.py — Instruction fine-tuning (SFT) DataLoader.

Provides a PyTorch Dataset and DataLoader for supervised fine-tuning on
(instruction, response) pairs. Formats prompts using a chat template and
masks the instruction tokens in the loss.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional

# TODO: Support multiple prompt templates (Alpaca, ChatML, LLaMA-3 chat, etc.)
# TODO: Add multi-turn conversation support
# TODO: Implement dynamic batching / padding to max length in batch
# TODO: Decide between the Alpaca text template below and the special-token
#       template in Encoder.encode_chat (<|user|> ... <|assistant|> ...). The
#       README describes the latter; only one of the two should survive.


ALPACA_PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


class SFTDataset(Dataset):
    """
    PyTorch Dataset for supervised fine-tuning on instruction-response pairs.

    Only response tokens contribute to the loss; instruction tokens are masked.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        seq_len: int = 2048,
        prompt_template: str = ALPACA_PROMPT_TEMPLATE,
    ):
        """
        Initialize the SFT dataset.

        Args:
            data_path: Path to a JSONL file with 'instruction' and 'response' fields.
            tokenizer: Tokenizer instance with encode/decode methods.
            seq_len: Maximum sequence length; longer samples will be truncated.
            prompt_template: Format string for the instruction prompt.

        TODO: Add support for loading from HuggingFace datasets hub.
        """
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.prompt_template = prompt_template
        self.samples: List[dict] = []
        # TODO: Call self._load() once implemented

    def _load(self) -> None:
        """
        Load and tokenize (instruction, response) pairs from JSONL.

        TODO: Tokenize instruction and response separately to build the loss mask.
        TODO: Skip samples where the combined length exceeds seq_len.
        """
        # TODO: Implement
        raise NotImplementedError

    def _format_prompt(self, instruction: str) -> str:
        """
        Apply the prompt template to an instruction string.

        Args:
            instruction: The raw instruction text.

        Returns:
            Formatted prompt string.
        """
        return self.prompt_template.format(instruction=instruction)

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
                'input_ids': LongTensor of shape (seq_len,)
                'labels':    LongTensor of shape (seq_len,), a copy of input_ids with
                             -100 on instruction and padding tokens. Not shifted —
                             the model shifts internally.
                'attention_mask': LongTensor of shape (seq_len,)

        TODO: Handle truncation when prompt + response exceed seq_len.
        """
        # TODO: Implement
        raise NotImplementedError


def build_sft_dataloader(
    data_path: str,
    tokenizer,
    seq_len: int = 2048,
    batch_size: int = 4,
    num_workers: int = 2,
    shuffle: bool = True,
) -> DataLoader:
    """
    Build a DataLoader for supervised fine-tuning.

    Args:
        data_path: Path to the SFT JSONL file.
        tokenizer: Tokenizer instance.
        seq_len: Maximum sequence length.
        batch_size: Batch size.
        num_workers: Number of DataLoader worker processes.
        shuffle: Whether to shuffle the dataset.

    Returns:
        Configured DataLoader instance.

    TODO: Add a collate_fn to handle variable-length padding within a batch.
    """
    # TODO: Implement
    raise NotImplementedError
