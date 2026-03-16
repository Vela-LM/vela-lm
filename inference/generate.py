"""
inference/generate.py — Text generation and sampling strategies.

Provides greedy decoding, top-k sampling, top-p (nucleus) sampling,
temperature scaling, and beam search for autoregressive text generation.
"""

import torch
import torch.nn.functional as F
from typing import Optional, List

# TODO: Add KV-cache integration for fast incremental decoding
# TODO: Implement beam search with length normalization
# TODO: Add repetition penalty (CTRL-style)
# TODO: Support batched generation with dynamic padding


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Set all logits outside the top-k to -inf.

    Args:
        logits: FloatTensor of shape (vocab_size,) or (batch, vocab_size).
        k: Number of top tokens to keep.

    Returns:
        Filtered logits tensor.
    """
    if k == 0:
        return logits
    values, _ = torch.topk(logits, k, dim=-1)
    threshold = values[..., -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    Apply nucleus (top-p) filtering: keep the smallest set of tokens whose
    cumulative probability exceeds p.

    Args:
        logits: FloatTensor of shape (vocab_size,) or (batch, vocab_size).
        p: Cumulative probability threshold (0 < p <= 1.0).

    Returns:
        Filtered logits tensor.

    TODO: Handle edge case where p = 1.0 (no filtering).
    """
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Shift right so the first token above threshold is kept
    sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > p
    sorted_logits[sorted_indices_to_remove] = float("-inf")

    # Scatter filtered logits back to original indexing
    # TODO: Implement scatter_ correctly for batched case
    raise NotImplementedError("top_p_filter scatter not yet implemented")


@torch.inference_mode()
def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    do_sample: bool = True,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate text autoregressively from a prompt.

    Args:
        model: VelaLM model instance (in eval mode).
        input_ids: LongTensor of shape (batch, prompt_len) — the prompt token IDs.
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Softmax temperature; lower = more deterministic.
        top_k: Top-k filtering parameter (0 to disable).
        top_p: Top-p nucleus sampling threshold (1.0 to disable).
        do_sample: If False, use greedy decoding.
        eos_token_id: Token ID that signals end of sequence.
        pad_token_id: Token ID used to pad finished sequences in a batch.

    Returns:
        LongTensor of shape (batch, prompt_len + max_new_tokens) with generated IDs.

    TODO: Implement KV-cache to avoid re-computing past key-values each step.
    TODO: Add early stopping when all sequences in batch have emitted EOS.
    TODO: Add repetition penalty.
    """
    model.eval()
    generated = input_ids.clone()

    for _ in range(max_new_tokens):
        # TODO: Trim to max_seq_len if needed
        _, logits = model(generated)
        next_token_logits = logits[:, -1, :]  # (batch, vocab_size)

        if temperature != 1.0:
            next_token_logits = next_token_logits / temperature

        if do_sample:
            if top_k > 0:
                next_token_logits = top_k_filter(next_token_logits, top_k)
            # TODO: Apply top_p_filter once implemented
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            # Greedy decoding
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)

        generated = torch.cat([generated, next_token], dim=1)

        if eos_token_id is not None and (next_token == eos_token_id).all():
            break

    return generated


def decode_output(token_ids: List[int], tokenizer) -> str:
    """
    Decode generated token IDs back to a human-readable string.

    Args:
        token_ids: List of integer token IDs.
        tokenizer: Tokenizer instance with a `decode` method.

    Returns:
        Decoded string with special tokens stripped.

    TODO: Strip prompt tokens before decoding if needed.
    TODO: Handle <eos> and other special tokens gracefully.
    """
    # TODO: Implement
    raise NotImplementedError
