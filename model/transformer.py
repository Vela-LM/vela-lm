"""
transformer.py — Transformer block (pre-norm decoder layer).

Implements a single transformer decoder block with pre-layer-norm,
causal self-attention, and a feed-forward network (FFN).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from model.attention import CausalSelfAttention

# TODO: Add SwiGLU / GeGLU activation variants for the FFN
# TODO: Support parallel attention + FFN (PaLM-style)
# TODO: Add optional cross-attention for encoder-decoder architectures


class FeedForward(nn.Module):
    """Position-wise feed-forward network (FFN) with configurable activation."""

    def __init__(
        self,
        d_model: int,
        d_ff: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
        activation: str = "gelu",
    ):
        """
        Initialize the FFN.

        Args:
            d_model: Model hidden dimension.
            d_ff: Inner FFN dimension; defaults to 4 * d_model.
            dropout: Dropout probability.
            bias: Whether to use bias in linear layers.
            activation: Activation function name ('gelu', 'relu', 'silu').

        TODO: Implement SwiGLU (requires two separate gate projections).
        """
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the FFN.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Output tensor of shape (batch, seq_len, d_model).

        TODO: Select activation function dynamically from self.activation.
        """
        x = self.fc1(x)
        x = F.gelu(x)  # TODO: Make activation configurable
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    """
    A single pre-norm transformer decoder block.

    Structure: LayerNorm -> CausalSelfAttention -> residual
               LayerNorm -> FeedForward          -> residual
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
        norm_eps: float = 1e-5,
    ):
        """
        Initialize the transformer block.

        Args:
            d_model: Hidden dimension.
            n_heads: Number of attention heads.
            d_ff: FFN inner dimension.
            dropout: Dropout probability.
            bias: Whether to use bias in attention and FFN layers.
            norm_eps: Epsilon for layer normalization.

        TODO: Replace nn.LayerNorm with RMSNorm for LLaMA-style models.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=norm_eps)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout, bias=bias)
        self.ffn = FeedForward(d_model, d_ff=d_ff, dropout=dropout, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[dict] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """
        Forward pass through one transformer block.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
            attention_mask: Optional attention mask.
            kv_cache: Optional KV cache for incremental decoding.

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        # Pre-norm attention with residual
        attention = self.attn(self.norm1(x), attention_mask, kv_cache)
        if kv_cache is not None:
            attention, kv_cache = attention
        x = x + self.resid_dropout(attention)
        # Pre-norm FFN with residual
        x = x + self.resid_dropout(self.ffn(self.norm2(x)))
        return (x, kv_cache) if kv_cache is not None else x
