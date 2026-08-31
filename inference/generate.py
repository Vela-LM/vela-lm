"""
inference/generate.py — Text generation and sampling strategies.

Provides greedy decoding, top-k sampling, top-p (nucleus) sampling,
temperature scaling, and beam search for autoregressive text generation.
"""

import torch
import torch.nn.functional as F
from typing import Callable, Iterator, List, Optional

# TODO: Add KV-cache integration for fast incremental decoding
# TODO: Implement beam search with length normalization
# TODO: Support batched generation with dynamic padding


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Set all logits outside the top-k to -inf.

    Args:
        logits: FloatTensor of shape (vocab_size,) or (batch, vocab_size).
        k: Number of top tokens to keep. 0 disables filtering.

    Returns:
        Filtered logits tensor.
    """
    if k <= 0:
        return logits

    k = min(k, logits.size(-1))
    values, _ = torch.topk(logits, k, dim=-1)
    threshold = values[..., -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    Apply nucleus (top-p) filtering: keep the smallest set of tokens whose
    cumulative probability exceeds p.

    Args:
        logits: FloatTensor of shape (vocab_size,) or (batch, vocab_size).
        p: Cumulative probability threshold (0 < p <= 1.0). 1.0 disables filtering.

    Returns:
        Filtered logits tensor, in the original token order.
    """
    if p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)

    # Subtracting each token's own probability keeps the first token that
    # crosses the threshold, so the nucleus is never empty.
    to_remove = (probs.cumsum(dim=-1) - probs) > p
    sorted_logits = sorted_logits.masked_fill(to_remove, float("-inf"))

    # Scatter back so the caller gets logits indexed by token ID again.
    return torch.empty_like(logits).scatter_(-1, sorted_indices, sorted_logits)


def repetition_penalty_filter(
    logits: torch.Tensor, generated: torch.Tensor, penalty: float
) -> torch.Tensor:
    """
    Push down the logits of tokens that already appeared (Keskar et al. 2019).

    Args:
        logits: FloatTensor of shape (batch, vocab_size).
        generated: LongTensor of shape (batch, seq_len) of tokens produced so far.
        penalty: 1.0 disables. Above 1.0 discourages repeats; 1.1 to 1.2 is the
            usual range, and much higher starts hurting fluency.

    Returns:
        Filtered logits tensor.
    """
    if penalty == 1.0:
        return logits

    score = torch.gather(logits, 1, generated)

    # Dividing would *raise* a negative logit, so negatives are multiplied
    # instead. Both directions move the score away from being chosen.
    score = torch.where(score < 0, score * penalty, score / penalty)

    return logits.scatter(1, generated, score)


@torch.inference_mode()
def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    do_sample: bool = True,
    repetition_penalty: float = 1.0,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    on_step: Optional[Callable[[dict], None]] = None,
    trace_top_n: int = 0,
    generator: Optional[torch.Generator] = None,
    use_kv_cache: bool = False,
) -> torch.Tensor:
    """
    Generate text autoregressively from a prompt.

    Args:
        model: VelaLM model instance.
        input_ids: LongTensor of shape (batch, prompt_len) — the prompt token IDs.
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Softmax temperature; 0 falls back to greedy decoding.
        top_k: Top-k filtering parameter (0 to disable).
        top_p: Top-p nucleus sampling threshold (1.0 to disable).
        do_sample: If False, use greedy decoding.
        repetition_penalty: Penalty on tokens already generated; 1.0 disables.
            Greedy decoding on a small model degenerates into loops without it.
        eos_token_id: Token ID that signals end of sequence.
        pad_token_id: Token ID used to pad sequences that have already finished.
        on_step: Optional callback receiving observable decoding metadata after
            each step. It never affects selection, so callers can inspect a
            run without creating a second generation implementation.
        trace_top_n: Number of post-processing candidates included in callback
            metadata. Has no effect unless ``on_step`` is supplied.
        generator: Optional random generator for reproducible sampling.

    Returns:
        LongTensor of shape (batch, prompt_len + n) with the generated IDs.

    TODO: Implement KV-cache to avoid re-computing past key-values each step.
    """
    output = input_ids.clone()
    for output, _ in generate_stream(
        model, input_ids, max_new_tokens=max_new_tokens, temperature=temperature,
        top_k=top_k, top_p=top_p, do_sample=do_sample,
        repetition_penalty=repetition_penalty, eos_token_id=eos_token_id,
        pad_token_id=pad_token_id, trace_top_n=trace_top_n, generator=generator,
        use_kv_cache=use_kv_cache,
    ):
        if on_step is not None:
            on_step(_)
    return output


@torch.inference_mode()
def generate_stream(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    do_sample: bool = True,
    repetition_penalty: float = 1.0,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    trace_top_n: int = 0,
    generator: Optional[torch.Generator] = None,
    use_kv_cache: bool = False,
) -> Iterator[tuple[torch.Tensor, dict]]:
    """Yield each canonical decoder step without re-running prior steps."""
    was_training = model.training
    model.eval()

    generated = input_ids.clone()
    batch_size = generated.size(0)

    # Track per sequence, so a sequence that emits EOS early stops contributing
    # instead of appending garbage until the whole batch happens to finish.
    finished = torch.zeros(batch_size, dtype=torch.bool, device=generated.device)
    past_key_values = None

    try:
        for step in range(max_new_tokens):
            # The model asserts on inputs longer than max_seq_len, so keep only
            # the most recent context window.
            context = generated[:, -model.max_seq_len :]
            cacheable = use_kv_cache and generated.size(1) <= model.max_seq_len
            if cacheable and past_key_values is not None:
                _, logits, past_key_values = model(
                    generated[:, -1:], past_key_values=past_key_values, use_cache=True
                )
            elif cacheable:
                _, logits, past_key_values = model(context, use_cache=True)
            else:
                _, logits = model(context)
                past_key_values = None
            raw_logits = logits[:, -1, :]  # (batch, vocab_size)

            # Before temperature and filtering: the penalty reshapes the
            # distribution, and the other knobs should act on the result.
            penalized_logits = repetition_penalty_filter(
                raw_logits, generated, repetition_penalty
            )

            greedy = not do_sample or temperature <= 0.0

            if greedy:
                selection_logits = penalized_logits
                next_token = selection_logits.argmax(dim=-1, keepdim=True)
            else:
                selection_logits = penalized_logits
                if temperature != 1.0:
                    selection_logits = selection_logits / temperature
                selection_logits = top_k_filter(selection_logits, top_k)
                selection_logits = top_p_filter(selection_logits, top_p)

                probs = F.softmax(selection_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1, generator=generator)

            probs = F.softmax(selection_logits, dim=-1)
            chosen_probs = probs.gather(1, next_token)
            trace_count = min(max(trace_top_n, 0), probs.size(-1))
            top_probs, top_ids = torch.topk(probs, trace_count, dim=-1) if trace_count else (None, None)
            trace = {
                "step": step, "context_ids": context.detach(), "generated_ids": generated.detach(),
                "raw_logits": raw_logits.detach(), "penalized_logits": penalized_logits.detach(),
                "selection_logits": selection_logits.detach(), "probabilities": probs.detach(),
                "token_ids": next_token.detach(), "probabilities_selected": chosen_probs.detach(),
                "top_token_ids": None if top_ids is None else top_ids.detach(),
                "top_probabilities": None if top_probs is None else top_probs.detach(), "greedy": greedy,
            }

            if pad_token_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_token, pad_token_id),
                    next_token,
                )

            generated = torch.cat([generated, next_token], dim=1)

            yield generated, trace

            if eos_token_id is not None:
                finished |= next_token.squeeze(1) == eos_token_id
                if finished.all():
                    break
    finally:
        model.train(was_training)



def decode_output(token_ids: List[int], tokenizer, skip_special: bool = True) -> str:
    """
    Decode generated token IDs back to a human-readable string.

    Args:
        token_ids: List of integer token IDs.
        tokenizer: Encoder instance (see data/encoder.py).
        skip_special: Drop special tokens instead of rendering them.

    Returns:
        Decoded string.
    """
    return tokenizer.decode(list(token_ids), skip_special=skip_special)
