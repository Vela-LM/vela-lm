"""
attention.py — Causal multi-head self-attention.

Implements scaled dot-product attention with a causal (autoregressive) mask,
supporting both standard and grouped-query attention (GQA).
"""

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
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        # Q, K, V projections fused into a single linear layer
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def _build_attn_mask(
        self, attention_mask: torch.Tensor, seq_len: int
    ) -> torch.Tensor:
        """
        Combine the causal mask with a padding mask.

        Args:
            attention_mask: Boolean/int mask of shape (batch, seq_len), where
                1 (or True) marks a real token and 0 marks padding.
            seq_len: Query/key sequence length.

        Returns:
            Boolean mask of shape (batch, 1, seq_len, seq_len); True means
            "this query may attend to this key".
        """
        device = attention_mask.device

        # (seq_len, seq_len) lower-triangular: position i may see keys j <= i
        causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()

        # (batch, 1, 1, seq_len): padded keys are never attended to
        pad = attention_mask.bool().view(-1, 1, 1, seq_len)

        mask = causal.view(1, 1, seq_len, seq_len) & pad

        # A query row that is fully masked makes softmax produce NaN, and that
        # NaN then spreads through the residual stream to every later position.
        # Let every position attend to itself so no row is ever empty; padded
        # positions are excluded from the loss anyway.
        eye = torch.eye(seq_len, dtype=torch.bool, device=device)
        return mask | eye.view(1, 1, seq_len, seq_len)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[dict] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
            attention_mask: Optional padding mask of shape (batch, seq_len),
                where 1 marks a real token and 0 marks padding.
            kv_cache: Optional prior key/value tensors for incremental decoding.

        Returns:
            Output tensor of shape (batch, seq_len, d_model).

        TODO: Apply RoPE to Q and K before computing attention scores.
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
        if kv_cache:
            k = torch.cat([kv_cache["key"], k], dim=2)
            v = torch.cat([kv_cache["value"], v], dim=2)

        # F.scaled_dot_product_attention already divides by sqrt(head_dim),
        # so no extra scaling is applied here.
        dropout_p = self.dropout if self.training else 0.0

        if attention_mask is None and not kv_cache:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=True
            )
        else:
            past_length = k.size(2) - T
            causal = torch.ones(T, k.size(2), dtype=torch.bool, device=x.device).tril(diagonal=past_length)
            if attention_mask is not None:
                key_mask = attention_mask.bool().view(B, 1, 1, T)
                if past_length:
                    key_mask = torch.cat([torch.ones(B, 1, 1, past_length, dtype=torch.bool, device=x.device), key_mask], dim=-1)
                causal = causal.view(1, 1, T, k.size(2)) & key_mask
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=causal,
                dropout_p=dropout_p,
            )

        # Merge heads back: (B, n_heads, T, head_dim) -> (B, T, d_model)
        out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        if kv_cache is not None:
            return out, {"key": k, "value": v}
        return out
