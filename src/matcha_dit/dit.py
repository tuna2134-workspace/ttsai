from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig
from .diff_attn import DifferentialAttention1D


class SinusoidalTimeEmbedding(nn.Module):
    """Map scalar timesteps in [0, 1] to sinusoidal embeddings followed by an MLP."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        # t: [B] in [0, 1]
        half = self.dim // 2
        if half > 0:
            denom = max(half - 1, 1)
            freqs = torch.exp(
                torch.arange(half, device=t.device, dtype=torch.float32)
                * -(math.log(10000.0) / denom)
            )
            args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
            emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        else:
            emb = torch.zeros(t.shape[0], 0, device=t.device, dtype=torch.float32)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        elif emb.shape[-1] > self.dim:
            emb = emb[..., : self.dim]
        emb = emb.to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(emb)


class RotaryEmbedding1D(nn.Module):
    """1D rotary positional embedding for attention heads."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (
            10000.0
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        seq_len: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, Tensor]:
        if device is None:
            device = self.inv_freq.device
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(dtype=dtype)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(dtype=dtype)
        return cos, sin


def apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Apply rotary embeddings to q and k of shape [B, H, T, D]."""
    # Normalize cos/sin to broadcast against [B, H, T, D].
    if cos.dim() == 2:  # [T, D]
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
    elif cos.dim() == 3:  # [H or 1, T, D]
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]

    def rotate_half(x: Tensor) -> Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        layer_idx: int = 0,
        use_diff_attn: bool = True,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dit_dim ({dim}) must be divisible by dit_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_diff_attn = use_diff_attn

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        if use_diff_attn:
            self.diff_attn = DifferentialAttention1D(
                dim, num_heads, layer_idx=layer_idx, dropout=dropout,
                use_qk_norm=use_qk_norm,
            )
        else:
            self.qkv = nn.Linear(dim, 3 * dim)
            self.proj = nn.Linear(dim, dim)
            self.rotary = RotaryEmbedding1D(self.head_dim)
        self.attn_dropout = nn.Dropout(dropout)

        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, c: Tensor, key_mask: Tensor | None = None) -> Tensor:
        """x: [B, T, dim], c: [B, dim], key_mask: [B, T] bool (True=valid)."""
        b, t, _ = x.shape

        modulation = self.adaLN_modulation(c)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            modulation.chunk(6, dim=-1)
        )

        # Attention with adaLN modulation.
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_mask = None
        if key_mask is not None:
            if key_mask.dim() == 3:  # [B, 1, T]
                key_mask = key_mask.squeeze(1)
            key_mask = key_mask.to(dtype=torch.bool)
            # Boolean SDPA mask: True means the key may be attended to.
            attn_mask = key_mask[:, None, None, :]

        if self.use_diff_attn:
            attn_out = self.diff_attn(h, attn_mask=attn_mask)
        else:
            qkv = self.qkv(h).reshape(b, t, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # [B, H, T, D]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            cos, sin = self.rotary(t, device=x.device, dtype=q.dtype)
            q, k = apply_rope(q, k, cos, sin)

            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
            )
            attn_out = attn_out.transpose(1, 2).reshape(b, t, self.dim)
            attn_out = self.proj(attn_out)
        x = x + gate_msa.unsqueeze(1) * self.attn_dropout(attn_out)

        # MLP with adaLN modulation.
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)

        if key_mask is not None:
            x = x * key_mask.unsqueeze(-1).to(dtype=x.dtype)

        return x


class FinalDiTLayer(nn.Module):
    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 2 * dim),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        self.linear = nn.Linear(dim, out_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class DiTVelocityEstimator(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Linear(
            2 * cfg.n_mels + cfg.encoder_dim, cfg.dit_dim
        )
        self.local_conv = nn.Sequential(
            nn.Conv1d(
                cfg.dit_dim,
                cfg.dit_dim,
                kernel_size=7,
                padding=3,
                groups=cfg.dit_dim,
            ),
            nn.SiLU(),
            nn.Conv1d(cfg.dit_dim, cfg.dit_dim, kernel_size=1),
        )
        nn.init.normal_(self.local_conv[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.local_conv[2].bias)
        self.time_embed = SinusoidalTimeEmbedding(cfg.dit_dim)
        if cfg.use_bert:
            self.bert_global_proj = nn.Sequential(
                nn.Linear(cfg.bert_dim, cfg.dit_dim),
                nn.SiLU(),
                nn.Linear(cfg.dit_dim, cfg.dit_dim),
            )
            nn.init.zeros_(self.bert_global_proj[-1].weight)
            nn.init.zeros_(self.bert_global_proj[-1].bias)
        if cfg.num_speakers > 1:
            self.spk_proj = nn.Sequential(
                nn.Linear(cfg.speaker_emb_dim, cfg.dit_dim),
                nn.SiLU(),
                nn.Linear(cfg.dit_dim, cfg.dit_dim),
            )
            nn.init.zeros_(self.spk_proj[-1].weight)
            nn.init.zeros_(self.spk_proj[-1].bias)
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    dim=cfg.dit_dim,
                    num_heads=cfg.dit_heads,
                    mlp_ratio=cfg.dit_mlp_ratio,
                    dropout=cfg.dit_dropout,
                    layer_idx=layer_idx,
                    use_diff_attn=cfg.use_diff_attn,
                    use_qk_norm=cfg.use_qk_norm,
                )
                for layer_idx in range(cfg.dit_layers)
            ]
        )
        self.final_layer = FinalDiTLayer(cfg.dit_dim, cfg.n_mels)

    def forward(
        self,
        x: Tensor,
        mu: Tensor,
        t: Tensor,
        mask: Tensor,
        h_cond: Tensor | None = None,
        style_cond: Tensor | None = None,
        spk_emb: Tensor | None = None,
    ) -> Tensor:
        # x, mu: [B, n_mels, T], t: [B], mask: [B, 1, T] (1=valid, 0=pad)
        key_mask = mask.squeeze(1).to(dtype=torch.bool)  # [B, T]
        if h_cond is None:
            h_cond = torch.zeros(
                x.shape[0],
                self.cfg.encoder_dim,
                x.shape[2],
                device=x.device,
                dtype=x.dtype,
            )

        # [B, T, 2 * n_mels + encoder_dim]
        h = torch.cat([x, mu, h_cond], dim=1).transpose(1, 2)
        h = self.input_proj(h) * key_mask.unsqueeze(-1).to(dtype=x.dtype)
        h = h + self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h * key_mask.unsqueeze(-1).to(dtype=h.dtype)

        c = self.time_embed(t.to(device=x.device, dtype=torch.float32))
        c = c.to(dtype=h.dtype)
        if self.cfg.use_bert and style_cond is not None:
            c = c + self.bert_global_proj(
                style_cond.to(device=c.device, dtype=c.dtype)
            )
        if self.cfg.num_speakers > 1 and spk_emb is not None:
            c = c + self.spk_proj(
                spk_emb.to(device=c.device, dtype=c.dtype)
            )

        for block in self.blocks:
            h = block(h, c, key_mask=key_mask)

        h = self.final_layer(h, c)  # [B, T, n_mels]
        v = h.transpose(1, 2)  # [B, n_mels, T]
        return v * mask.to(dtype=v.dtype)
