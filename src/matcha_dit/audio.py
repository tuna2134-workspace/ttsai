from __future__ import annotations

from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch import nn

from .config import AudioConfig


class MelSpectrogramExtractor(nn.Module):
    """Log-mel extractor matching charactr/vocos-mel-24khz preprocessing."""

    def __init__(self, cfg: AudioConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mel_mean = cfg.mel_mean
        self.mel_std = cfg.mel_std
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            n_mels=cfg.n_mels,
            center=True,
            power=1.0,
        )
        self.register_buffer("mel_mean_tensor", torch.tensor(float(cfg.mel_mean)))
        self.register_buffer("mel_std_tensor", torch.tensor(float(cfg.mel_std)))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        squeeze = waveform.dim() == 1
        if squeeze:
            waveform = waveform.unsqueeze(0)
        if waveform.dim() != 2:
            raise ValueError(
                f"Expected waveform of shape [T] or [B, T], got {tuple(waveform.shape)}"
            )
        waveform = waveform.float()
        mel = self.mel_spectrogram(waveform)
        log_mel = torch.log(torch.clamp(mel, min=1e-7))
        if squeeze:
            log_mel = log_mel.squeeze(0)
        return log_mel

    def normalize(self, mel: torch.Tensor) -> torch.Tensor:
        mean = self.mel_mean_tensor.to(device=mel.device, dtype=mel.dtype)
        std = self.mel_std_tensor.to(device=mel.device, dtype=mel.dtype)
        return (mel - mean) / std

    def denormalize(self, mel: torch.Tensor) -> torch.Tensor:
        mean = self.mel_mean_tensor.to(device=mel.device, dtype=mel.dtype)
        std = self.mel_std_tensor.to(device=mel.device, dtype=mel.dtype)
        return mel * std + mean


def load_audio(path: str | Path, target_sr: int = 24000) -> torch.Tensor:
    data, sr = sf.read(str(path), dtype="float32")
    wave = torch.from_numpy(data).float()

    if wave.dim() == 2:
        wave = wave.mean(dim=1)
    elif wave.dim() != 1:
        wave = wave.reshape(-1)

    if sr != target_sr:
        wave = torchaudio.functional.resample(wave, sr, target_sr)

    peak = wave.abs().max()
    if peak > 1.0:
        wave = wave / peak
    wave = torch.clamp(wave, -1.0, 1.0)
    return wave.contiguous().to(torch.float32)
