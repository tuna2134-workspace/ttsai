from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig
from .dit import DiTVelocityEstimator
from .encoder import DurationPredictor, TextEncoder, sequence_mask
from .mas import monotonic_align


def generate_path(duration: Tensor, mask: Tensor) -> Tensor:
    """Build a monotonic alignment matrix from per-token durations.

    Args:
        duration: [B, 1, T_text] non-negative frame counts.
        mask: [B, T_text, T_mel] float valid-pair mask.
    """
    duration = duration.squeeze(1)  # [B, T_text]
    b, t_text = duration.shape
    t_mel = mask.shape[2]
    cum_dur = torch.cumsum(duration, dim=1)  # [B, T_text]
    path = (
        sequence_mask(cum_dur.reshape(-1), max_len=t_mel)
        .reshape(b, t_text, t_mel)
        .to(dtype=mask.dtype)
    )
    path = path - F.pad(path, (0, 0, 1, 0))[:, :-1, :]
    return path * mask


class MatchaDiT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = TextEncoder(cfg)
        self.duration_predictor = DurationPredictor(cfg)
        self.decoder = DiTVelocityEstimator(cfg)
        if cfg.num_speakers > 1:
            self.speaker_emb = nn.Embedding(
                cfg.num_speakers, cfg.speaker_emb_dim
            )

    def _get_spk_emb(
        self,
        speaker_ids: Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> Tensor | None:
        if self.cfg.num_speakers <= 1:
            return None
        if speaker_ids is None:
            speaker_ids = torch.zeros(
                batch_size, dtype=torch.long, device=device
            )
        return self.speaker_emb(
            speaker_ids.to(device=device, dtype=torch.long)
        )

    def compute_loss(
        self,
        text_ids: Tensor,
        text_lengths: Tensor,
        mel: Tensor,
        mel_lengths: Tensor,
        bert_feat: Tensor | None = None,
        speaker_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.cfg
        spk_emb = self._get_spk_emb(speaker_ids, mel.shape[0], mel.device)
        h, mu_x, x_mask = self.encoder(
            text_ids, text_lengths, bert_feat=bert_feat, spk_emb=spk_emb
        )
        # h: [B, C, T_x], mu_x: [B, n_mels, T_x], x_mask: [B, 1, T_x]
        b, n_mels, t_text = mu_x.shape
        t_mel = mel.shape[2]

        y_mask = sequence_mask(mel_lengths, max_len=t_mel).unsqueeze(1)
        y_mask = y_mask.to(device=mu_x.device, dtype=x_mask.dtype)  # [B, 1, T_y]
        attn_mask = x_mask.transpose(1, 2) * y_mask  # [B, T_x, T_y]

        with torch.no_grad():
            mu_x_f = mu_x.float()
            mel_f = mel.float()
            const = -0.5 * n_mels * math.log(2.0 * math.pi)
            neg_cent = (
                -0.5 * (mel_f**2).sum(1, keepdim=True)
                + torch.matmul(mu_x_f.transpose(1, 2), mel_f)
                - 0.5 * (mu_x_f**2).sum(1).unsqueeze(-1)
                + const
            )  # [B, T_x, T_y]
            attn = monotonic_align(neg_cent, attn_mask)

        w = attn.sum(dim=2).unsqueeze(1)  # [B, 1, T_x]
        w_mask = (w > 0).to(dtype=x_mask.dtype) * x_mask
        log_w_gt = torch.log(w.clamp(min=1.0)) * w_mask
        log_w_pred = self.duration_predictor(
            h.detach(), x_mask, spk_emb=spk_emb
        )
        dur_loss = torch.sum(((log_w_pred - log_w_gt) ** 2) * w_mask) / w_mask.sum().clamp(min=1.0)

        mu_y = torch.matmul(mu_x, attn.to(dtype=mu_x.dtype)) * y_mask
        h_y = torch.matmul(h, attn.to(dtype=h.dtype)) * y_mask
        prior_loss = torch.sum(
            0.5 * ((mel - mu_y) ** 2 + math.log(2.0 * math.pi)) * y_mask
        ) / (y_mask.sum() * n_mels).clamp(min=1.0)

        u = torch.randn(b, device=mel.device, dtype=torch.float32)
        t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4).to(dtype=mel.dtype)
        z = torch.randn_like(mel)
        t_exp = t.view(b, 1, 1)
        x_t = (1.0 - (1.0 - cfg.sigma_min) * t_exp) * z + t_exp * mel
        u_t = mel - (1.0 - cfg.sigma_min) * z

        style_global: Tensor | None = None
        if cfg.use_bert and bert_feat is not None:
            style_global = (
                bert_feat.to(device=mel.device, dtype=mel.dtype) * x_mask
            ).sum(dim=-1) / x_mask.sum(dim=-1).clamp(min=1.0)  # [B, bert_dim]

        if self.training and cfg.cfg_drop_prob > 0:
            drop_mask = (torch.rand(b, 1, 1, device=mel.device) >= cfg.cfg_drop_prob).to(
                dtype=mu_y.dtype
            )
            mu_cond = mu_y * drop_mask
            h_cond = h_y * drop_mask
            if style_global is not None:
                style_global = style_global * drop_mask.squeeze(-1)
            spk_cond = (
                spk_emb * drop_mask.squeeze(-1)
                if spk_emb is not None
                else None
            )
        else:
            mu_cond = mu_y
            h_cond = h_y
            spk_cond = spk_emb

        v_pred = self.decoder(
            x_t,
            mu_cond.to(dtype=x_t.dtype),
            t,
            y_mask,
            h_cond=h_cond.to(dtype=x_t.dtype),
            style_cond=style_global,
            spk_emb=spk_cond,
        )
        diff_loss = torch.sum(((v_pred - u_t) ** 2) * y_mask) / (
            y_mask.sum() * n_mels
        ).clamp(min=1.0)

        loss = diff_loss + prior_loss + dur_loss
        return {
            "loss": loss,
            "diff_loss": diff_loss,
            "prior_loss": prior_loss,
            "dur_loss": dur_loss,
        }

    @torch.inference_mode()
    def synthesize(
        self,
        text_ids: Tensor,
        text_lengths: Tensor,
        n_timesteps: int = 10,
        temperature: float = 0.667,
        length_scale: float = 1.0,
        cfg_scale: float = 1.5,
        solver: str = "midpoint",
        bert_feat: Tensor | None = None,
        speaker_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if solver not in ("euler", "midpoint"):
            raise ValueError(f"Unsupported solver: {solver!r}")

        spk_emb = self._get_spk_emb(
            speaker_ids, text_ids.shape[0], text_ids.device
        )
        h, mu_x, x_mask = self.encoder(
            text_ids, text_lengths, bert_feat=bert_feat, spk_emb=spk_emb
        )

        log_w = self.duration_predictor(h, x_mask, spk_emb=spk_emb)
        w = torch.exp(log_w.clamp(min=-10.0, max=6.0)) * x_mask * length_scale
        w_ceil = torch.ceil(w).clamp(min=1.0) * x_mask  # [B, 1, T_x]

        y_lengths = (
            w_ceil.sum(dim=-1).squeeze(1).to(dtype=torch.float32).round().long()
        )  # [B]
        t_mel = max(int(y_lengths.max().item()), 1) if y_lengths.numel() > 0 else 1
        y_mask = sequence_mask(y_lengths, max_len=t_mel).unsqueeze(1)
        y_mask = y_mask.to(device=mu_x.device, dtype=mu_x.dtype)  # [B, 1, T_y]
        attn_mask = x_mask.transpose(1, 2).to(dtype=mu_x.dtype) * y_mask
        attn = generate_path(w_ceil.to(dtype=attn_mask.dtype), attn_mask)
        mu_y = torch.matmul(mu_x, attn.to(dtype=mu_x.dtype)) * y_mask
        h_y = torch.matmul(h, attn.to(dtype=h.dtype)) * y_mask

        x = torch.randn_like(mu_y) * temperature * y_mask

        style_global: Tensor | None = None
        if self.cfg.use_bert and bert_feat is not None:
            style_global = (
                bert_feat.to(device=mu_x.device, dtype=mu_x.dtype) * x_mask
            ).sum(dim=-1) / x_mask.sum(dim=-1).clamp(min=1.0)

        b = mu_y.shape[0]
        use_cfg = cfg_scale != 1.0
        if use_cfg:
            zero_mu = torch.zeros_like(mu_y)
            zero_h = torch.zeros_like(h_y)
            mu_in = torch.cat([mu_y, zero_mu], dim=0)
            h_in = torch.cat([h_y, zero_h], dim=0)
            mask_in = torch.cat([y_mask, y_mask], dim=0)
            style_in = (
                torch.cat([style_global, torch.zeros_like(style_global)], dim=0)
                if style_global is not None
                else None
            )
            spk_in = (
                torch.cat([spk_emb, torch.zeros_like(spk_emb)], dim=0)
                if spk_emb is not None
                else None
            )

        def velocity(x_cur: Tensor, t_val: float) -> Tensor:
            if use_cfg:
                t_batch = torch.full(
                    (2 * b,), t_val, device=x_cur.device, dtype=torch.float32
                )
                v = self.decoder(
                    torch.cat([x_cur, x_cur], dim=0),
                    mu_in,
                    t_batch,
                    mask_in,
                    h_cond=h_in,
                    style_cond=style_in,
                    spk_emb=spk_in,
                )
                v_cond, v_uncond = v.chunk(2, dim=0)
                return v_uncond + cfg_scale * (v_cond - v_uncond)
            t_batch = torch.full(
                (b,), t_val, device=x_cur.device, dtype=torch.float32
            )
            return self.decoder(
                x_cur,
                mu_y,
                t_batch,
                y_mask,
                h_cond=h_y,
                style_cond=style_global,
                spk_emb=spk_emb,
            )

        dt = 1.0 / n_timesteps
        for step in range(n_timesteps):
            t0 = step * dt
            if solver == "euler":
                v = velocity(x, t0)
                x = x + dt * v
            else:
                v1 = velocity(x, t0)
                x_mid = x + 0.5 * dt * v1
                v2 = velocity(x_mid, t0 + 0.5 * dt)
                x = x + dt * v2
            x = x * y_mask

        return {
            "mel": x,
            "mel_lengths": y_lengths,
            "mu_y": mu_y,
            "durations": w_ceil.squeeze(1),
        }
