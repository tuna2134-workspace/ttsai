from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .diff_attn import DifferentialAttention1D


def sequence_mask(
    lengths: torch.Tensor, max_len: int | None = None
) -> torch.Tensor:
    """Return a bool mask [B, T] where True indicates a valid position."""
    lengths = lengths.to(dtype=torch.long)
    if max_len is None:
        max_len = int(lengths.max().item()) if lengths.numel() > 0 else 0
    if max_len <= 0:
        return torch.zeros(
            (lengths.shape[0], 0), dtype=torch.bool, device=lengths.device
        )
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    lengths = lengths.clamp(min=0, max=max_len).unsqueeze(1)
    return positions < lengths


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


def apply_rope(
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
        q_rot = q * cos + _rotate_half(q) * sin
        k_rot = k * cos + _rotate_half(k) * sin
        return q_rot, k_rot

    if rope_d * 2 == d:
        q1, q2 = q[..., :rope_d], q[..., rope_d:]
        k1, k2 = k[..., :rope_d], k[..., rope_d:]
        q_rot = torch.cat(
            [q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1
        )
        k_rot = torch.cat(
            [k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1
        )
        return q_rot, k_rot

    # Fallback: rotate the first even portion, leave the remainder untouched.
    q_head = q[..., :rope_d]
    k_head = k[..., :rope_d]
    q_rot = q_head * cos + _rotate_half(q_head) * sin
    k_rot = k_head * cos + _rotate_half(k_head) * sin
    q_out = torch.cat([q_rot, q[..., rope_d:]], dim=-1)
    k_out = torch.cat([k_rot, k[..., rope_d:]], dim=-1)
    return q_out, k_out


class ConvPrenet(nn.Module):
    """Stack of 3 masked Conv1d blocks with residual connections."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dropout: float = 0.1,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(channels, channels, kernel_size, padding=padding)
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(channels) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], x_mask: [B, 1, T]
        for conv, norm in zip(self.convs, self.norms):
            residual = x
            h = conv(x)
            h = norm(h.transpose(1, 2)).transpose(1, 2)
            h = F.relu(h)
            h = self.dropout(h)
            x = (h + residual) * x_mask
        return x


class _RoPEAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(
                f"encoder_dim ({dim}) must be divisible by "
                f"encoder_heads ({heads})"
            )
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.rope = RotaryEmbedding1D(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, T, C], key_mask: [B, 1, 1, T] bool (True = valid)
        b_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(
            b_size, seq_len, self.heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(x).view(
            b_size, seq_len, self.heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(x).view(
            b_size, seq_len, self.heads, self.head_dim
        ).transpose(1, 2)

        cos, sin = self.rope(seq_len, x.device, q.dtype)
        q, k = apply_rope(q, k, cos, sin)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=key_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(b_size, seq_len, self.dim)
        out = self.out_proj(out)
        return out * attn_mask


class _TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        dim = cfg.encoder_dim
        self.use_diff_attn = cfg.use_diff_attn
        self.norm1 = nn.LayerNorm(dim)
        if cfg.use_diff_attn:
            self.attn = DifferentialAttention1D(
                dim,
                cfg.encoder_heads,
                layer_idx=layer_idx,
                dropout=cfg.encoder_dropout,
                use_qk_norm=cfg.use_qk_norm,
            )
        else:
            self.attn = _RoPEAttention(
                dim, cfg.encoder_heads, cfg.encoder_dropout
            )
        self.attn_dropout = nn.Dropout(cfg.encoder_dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, cfg.encoder_ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.encoder_dropout),
            nn.Linear(cfg.encoder_ffn_dim, dim),
            nn.Dropout(cfg.encoder_dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        # token_mask: [B, T, 1] float
        h = self.norm1(x)
        if self.use_diff_attn:
            h = self.attn(h, attn_mask=key_mask) * token_mask
        else:
            h = self.attn(h, key_mask, token_mask)
        h = self.attn_dropout(h)
        x = (x + h) * token_mask
        h = self.norm2(x)
        h = self.ffn(h)
        x = (x + h) * token_mask
        return x


class TextEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(
            cfg.vocab_size, cfg.encoder_dim, padding_idx=0
        )
        self.embed_scale = math.sqrt(cfg.encoder_dim)
        self.prenet = ConvPrenet(
            cfg.encoder_dim, kernel_size=5, dropout=cfg.encoder_dropout
        )
        if cfg.use_bert:
            self.bert_proj = nn.Conv1d(cfg.bert_dim, cfg.encoder_dim, 1)
            nn.init.zeros_(self.bert_proj.weight)
            nn.init.zeros_(self.bert_proj.bias)
        if cfg.num_speakers > 1:
            self.spk_proj = nn.Linear(cfg.speaker_emb_dim, cfg.encoder_dim)
            nn.init.zeros_(self.spk_proj.weight)
            nn.init.zeros_(self.spk_proj.bias)
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(cfg, layer_idx=layer_idx)
                for layer_idx in range(cfg.encoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.encoder_dim)
        self.proj_m = nn.Conv1d(cfg.encoder_dim, cfg.n_mels, 1)

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        bert_feat: torch.Tensor | None = None,
        spk_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, T_text] long tokens
        b_size, seq_len = x.shape
        lengths = x_lengths.to(device=x.device)
        valid = sequence_mask(lengths, max_len=seq_len)  # [B, T] bool
        # [B, T, C] -> [B, C, T]
        h = self.embedding(x) * self.embed_scale
        x_mask = valid.unsqueeze(1).to(dtype=h.dtype)  # [B, 1, T]
        h = h.transpose(1, 2) * x_mask
        h = self.prenet(h, x_mask)
        if self.cfg.use_bert and bert_feat is not None:
            bert_h = self.bert_proj(
                bert_feat.to(device=h.device, dtype=h.dtype)
            )
            h = h + bert_h * x_mask
        h = h.transpose(1, 2)  # [B, T, C]

        token_mask = x_mask.transpose(1, 2)  # [B, T, 1]
        # Key padding mask for SDPA: True means attend.
        key_mask = valid.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
        # Ensure every query has at least one valid key to avoid NaNs.
        no_valid = ~key_mask.any(dim=-1, keepdim=True)
        if no_valid.any():
            key_mask = key_mask.clone()
            key_mask[..., 0] = key_mask[..., 0] | no_valid.squeeze(-1)

        for block in self.blocks:
            h = block(h, key_mask, token_mask)

        h = self.final_norm(h) * token_mask
        h = h.transpose(1, 2) * x_mask  # [B, C, T]
        if self.cfg.num_speakers > 1 and spk_emb is not None:
            h = h + self.spk_proj(
                spk_emb.to(device=h.device, dtype=h.dtype)
            ).unsqueeze(-1) * x_mask
        mu_x = self.proj_m(h) * x_mask  # [B, n_mels, T]
        return h, mu_x, x_mask


class DurationPredictor(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        kernel_size = cfg.duration_predictor_kernel_size
        padding = kernel_size // 2
        channels = cfg.duration_predictor_channels
        dropout = cfg.duration_predictor_dropout
        self.conv1 = nn.Conv1d(
            cfg.encoder_dim, channels, kernel_size, padding=padding
        )
        self.norm1 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size, padding=padding
        )
        self.norm2 = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Conv1d(channels, 1, 1)
        if cfg.num_speakers > 1:
            self.spk_proj = nn.Linear(cfg.speaker_emb_dim, cfg.encoder_dim)
            nn.init.zeros_(self.spk_proj.weight)
            nn.init.zeros_(self.spk_proj.bias)

    def forward(
        self,
        h: torch.Tensor,
        x_mask: torch.Tensor,
        spk_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # h: [B, C, T], x_mask: [B, 1, T]
        if self.cfg.num_speakers > 1 and spk_emb is not None:
            h = h + self.spk_proj(
                spk_emb.to(device=h.device, dtype=h.dtype)
            ).unsqueeze(-1) * x_mask
        h = h * x_mask
        h = self.conv1(h)
        h = self.norm1(h.transpose(1, 2)).transpose(1, 2)
        h = F.relu(h) * x_mask
        h = self.dropout(h)

        h = self.conv2(h)
        h = self.norm2(h.transpose(1, 2)).transpose(1, 2)
        h = F.relu(h) * x_mask
        h = self.dropout(h)

        log_w = self.proj(h) * x_mask
        return log_w
