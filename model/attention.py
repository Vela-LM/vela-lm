"""
attention.py — Causal multi-head self-attention.

Implements scaled dot-product attention with a causal (autoregressive) mask,
supporting both standard and grouped-query attention (GQA).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

# TODO: Add Flash Attention 2 integration via `flash_attn` package
# TODO: Implement rotary position embeddings (RoPE)
# TODO: Add KV-cache support for efficient inference
# TODO: Support grouped-query attention (GQA) for reduced KV memory


class CausalSelfAttention(nn.Module):
    """
    Causal multi-head self-attention layer.

    Applies scaled dot-product attention with a causal mask so each
    position can only attend to previous positions (autoregressive).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        """
        Initialize causal self-attention.

        Args:
            d_model: Model hidden dimension (must be divisible by n_heads).
            n_heads: Number of attention heads.
            dropout: Dropout probability applied to attention weights.
            bias: Whether to include bias in projection layers.

        TODO: Assert d_model % n_heads == 0.
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(self.head_dim)
        self.dropout = dropout

        # Q, K, V projections fused into a single linear layer
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)

        # TODO: Register causal mask as a buffer (triangular mask)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[dict] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
            attention_mask: Optional boolean mask of shape (batch, seq_len).
            kv_cache: Optional KV cache dict for incremental decoding.

        Returns:
            Output tensor of shape (batch, seq_len, d_model).

        TODO: Apply RoPE to Q and K before computing attention scores.
        TODO: Use F.scaled_dot_product_attention when torch >= 2.0.
        TODO: Store updated K, V in kv_cache for autoregressive generation.
        """
        B, T, C = x.shape

        # Project to Q, K, V
        qkv = self.qkv_proj(x)  # (B, T, 3 * d_model)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape to (B, n_heads, T, head_dim)
        def reshape(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = reshape(q), reshape(k), reshape(v)

        # TODO: Implement scaled dot-product attention with causal mask
        # attn_weights = (q @ k.transpose(-2, -1)) / self.scale
        # Apply causal mask ...
        # attn_weights = F.softmax(attn_weights, dim=-1)
        # out = attn_weights @ v

        raise NotImplementedError("Attention forward pass not yet implemented")
