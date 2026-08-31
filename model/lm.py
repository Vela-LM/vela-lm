"""
lm.py — Full autoregressive language model.

Assembles the token embedding, positional embedding, stack of transformer
blocks, final layer norm, and language model head into a complete model.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from model.transformer import TransformerBlock

# TODO: Implement gradient checkpointing for memory-efficient training
# TODO: Add model initialization (e.g., GPT-2-style scaled init)
# TODO: Support loading from HuggingFace model hub


class VelaLM(nn.Module):
    """
    Vela Language Model — a decoder-only transformer LM.

    Inputs: token IDs -> transformer stack -> logits over vocabulary.
    Loss: cross-entropy on next-token prediction.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        d_ff: Optional[int] = None,
        max_seq_len: int = 2048,
        dropout: float = 0.1,
        bias: bool = False,
        norm_eps: float = 1e-5,
        tie_weights: bool = True,
    ):
        """
        Initialize the language model.

        Args:
            vocab_size: Size of the token vocabulary.
            d_model: Hidden dimension.
            n_layers: Number of transformer blocks.
            n_heads: Number of attention heads per block.
            d_ff: FFN inner dimension (defaults to 4 * d_model).
            max_seq_len: Maximum supported sequence length.
            dropout: Dropout probability.
            bias: Whether to use bias in attention and FFN.
            norm_eps: LayerNorm epsilon.
            tie_weights: Share one matrix between the token embedding and the
                LM head. They are the same shape and learn near-mirror jobs, so
                tying costs nothing in quality and often helps at small scale.
                It also removes vocab_size * d_model parameters: 28% of the
                v0.1 model, 18% of v1.0.

        TODO: Add support for RoPE and remove learned positional embeddings.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)  # TODO: Replace with RoPE
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    bias=bias,
                    norm_eps=norm_eps,
                )
                for _ in range(n_layers)
            ]
        )

        self.norm = nn.LayerNorm(d_model, eps=norm_eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self._init_weights()

        # Tie after init, so the shared matrix is initialised once.
        self.tie_weights = tie_weights
        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

    def _init_weights(self) -> None:
        """
        Initialize model weights.

        TODO: Apply scaled normal init (std = 0.02 / sqrt(2 * n_layers)) to
              residual projection layers as in GPT-2.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[list[dict]] = None,
        use_cache: bool = False,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor] | Tuple[Optional[torch.Tensor], torch.Tensor, list[dict]]:
        """
        Forward pass.

        Args:
            input_ids: LongTensor of shape (batch, seq_len).
            attention_mask: Optional mask of shape (batch, seq_len).
            labels: Optional LongTensor of shape (batch, seq_len) for loss computation.
                    Pass an *unshifted* copy of input_ids — the next-token shift is
                    applied here. Positions with value -100 are ignored in the loss.

        Returns:
            Tuple of (loss, logits):
                loss: Scalar cross-entropy loss if labels provided, else None.
                logits: FloatTensor of shape (batch, seq_len, vocab_size).

        TODO: Enable gradient checkpointing via torch.utils.checkpoint.
        """
        B, T = input_ids.shape
        past_length = 0 if past_key_values is None else past_key_values[0]["key"].size(2)
        assert T + past_length <= self.max_seq_len, f"Sequence length {T + past_length} exceeds max {self.max_seq_len}"

        positions = torch.arange(past_length, past_length + T, device=input_ids.device).unsqueeze(0)
        x = self.emb_dropout(self.token_emb(input_ids) + self.pos_emb(positions))

        next_key_values = []
        for index, block in enumerate(self.blocks):
            if use_cache:
                x, cache = block(x, attention_mask=attention_mask, kv_cache={} if past_key_values is None else past_key_values[index])
                next_key_values.append(cache)
            else:
                x = block(x, attention_mask=attention_mask)

        x = self.norm(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if labels is not None:
            # Shift the labels rather than the logits. Slicing the logits gives
            # a non-contiguous view, so .contiguous() there copies the whole
            # (batch, seq_len, vocab_size) tensor -- 1.05GB at the v1.0 config.
            # logits comes straight out of nn.Linear and is already contiguous,
            # so view() on it is free. The final position gets label -100 and is
            # ignored, which is exactly what dropping it would have done.
            ignore = labels.new_full((B, 1), -100)
            shift_labels = torch.cat([labels[:, 1:], ignore], dim=1)
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.vocab_size),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )

        return (loss, logits, next_key_values) if use_cache else (loss, logits)

    def num_parameters(self, trainable_only: bool = True) -> int:
        """
        Count model parameters.

        Args:
            trainable_only: If True, count only trainable parameters.

        Returns:
            Parameter count as an integer.
        """
        params = self.parameters() if not trainable_only else filter(lambda p: p.requires_grad, self.parameters())
        return sum(p.numel() for p in params)
