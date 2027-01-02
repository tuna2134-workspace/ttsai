from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """Root-mean-square normalization over the last dimension."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        norm = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_norm = (x_f * torch.rsqrt(norm + self.eps)).to(dtype=x.dtype)
        return x_norm * self.weight


def lambda_init_fn(layer_idx: int) -> float:
    """Compute the initial differential attention lambda for a 0-indexed layer."""
    return 0.8 - 0.6 * math.exp(-0.3 * layer_idx)


class RotaryEmbedding1D(nn.Module):
    """1-D rotary positional embeddings for attention heads."""

    def __init__(
        self, head_dim: int, max_len: int = 8192, base: float = 10000.0
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_len = max_len
        self.dim = head_dim - (head_dim % 2)
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, self.dim, 2, dtype=torch.float32)
                / max(self.dim, 1)
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(
            seq_len, device=device, dtype=torch.float32
        )
        freqs = torch.outer(positions, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to q and k of shape [B, H, T, D]."""
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    d = q.shape[-1]
    rope_d = cos.shape[-1]

    if rope_d == d:
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin

    if rope_d * 2 == d:
        q1, q2 = q[..., :rope_d], q[..., rope_d:]
        k1, k2 = k[..., :rope_d], k[..., rope_d:]
        q_rot = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        k_rot = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        return q_rot, k_rot

    q_head = q[..., :rope_d]
    k_head = k[..., :rope_d]
    q_rot = q_head * cos + _rotate_half(q_head) * sin
    k_rot = k_head * cos + _rotate_half(k_head) * sin
    q_out = torch.cat([q_rot, q[..., rope_d:]], dim=-1)
    k_out = torch.cat([k_rot, k[..., rope_d:]], dim=-1)
    return q_out, k_out


class DifferentialAttention1D(nn.Module):
    """Differential Transformer attention (Ye et al., 2024)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        layer_idx: int = 0,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})"
            )
        head_dim = dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be even for differential attention"
            )
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.half_head_dim = head_dim // 2
        self.dropout = dropout
        self.use_qk_norm = use_qk_norm
        if self.use_qk_norm:
            self.q1_norm = RMSNorm(self.half_head_dim, eps=1e-5)
            self.k1_norm = RMSNorm(self.half_head_dim, eps=1e-5)
            self.q2_norm = RMSNorm(self.half_head_dim, eps=1e-5)
            self.k2_norm = RMSNorm(self.half_head_dim, eps=1e-5)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.rope = RotaryEmbedding1D(self.half_head_dim)

        init_std = 0.1
        self.lambda_q1 = nn.Parameter(torch.empty(self.half_head_dim))
        self.lambda_k1 = nn.Parameter(torch.empty(self.half_head_dim))
        self.lambda_q2 = nn.Parameter(torch.empty(self.half_head_dim))
        self.lambda_k2 = nn.Parameter(torch.empty(self.half_head_dim))
        nn.init.normal_(self.lambda_q1, mean=0.0, std=init_std)
        nn.init.normal_(self.lambda_k1, mean=0.0, std=init_std)
        nn.init.normal_(self.lambda_q2, mean=0.0, std=init_std)
        nn.init.normal_(self.lambda_k2, mean=0.0, std=init_std)
        self.lambda_init = lambda_init_fn(layer_idx)

        self.subln = RMSNorm(self.head_dim, eps=1e-5)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        # x: [B, T, dim], attn_mask: [B, 1, 1, T] bool (True = valid key)
        b, t, _ = x.shape
        h = self.num_heads
        d = self.head_dim

        q = self.q_proj(x).view(b, t, h, d)
        q1, q2 = q.chunk(2, dim=-1)
        q1 = q1.transpose(1, 2)  # [B, H, T, half]
        q2 = q2.transpose(1, 2)

        k = self.k_proj(x).view(b, t, h, d)
        k1, k2 = k.chunk(2, dim=-1)
        k1 = k1.transpose(1, 2)
        k2 = k2.transpose(1, 2)

        v = self.v_proj(x).view(b, t, h, d).transpose(1, 2)  # [B, H, T, d]

        if self.use_qk_norm:
            q1 = self.q1_norm(q1)
            k1 = self.k1_norm(k1)
            q2 = self.q2_norm(q2)
            k2 = self.k2_norm(k2)

        cos, sin = self.rope(t, x.device, q1.dtype)
        q1, k1 = _apply_rope(q1, k1, cos, sin)
        q2, k2 = _apply_rope(q2, k2, cos, sin)

        dropout_p = self.dropout if self.training else 0.0
        attn1 = F.scaled_dot_product_attention(
            q1, k1, v, attn_mask=attn_mask, dropout_p=dropout_p
        )
        attn2 = F.scaled_dot_product_attention(
            q2, k2, v, attn_mask=attn_mask, dropout_p=dropout_p
        )

        lambda_1 = torch.exp(
            torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float().clamp(-2.0, 1.0)
        )
        lambda_2 = torch.exp(
            torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float().clamp(-2.0, 1.0)
        )
        lambda_full = lambda_1 - lambda_2 + self.lambda_init

        out = attn1.float() - lambda_full * attn2.float()
        out = (self.subln(out) * (1.0 - self.lambda_init)).to(dtype=attn1.dtype)
        out = out.transpose(1, 2).contiguous().view(b, t, self.dim)
        return self.out_proj(out)
