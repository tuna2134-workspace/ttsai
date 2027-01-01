from __future__ import annotations

import torch
import torch.nn as nn

from .config import AudioConfig


class VocosVocoder(nn.Module):
    def __init__(self, vocos_model: nn.Module, audio_cfg: AudioConfig | None = None) -> None:
        super().__init__()
        self.vocos = vocos_model
        self.audio_cfg = audio_cfg

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "charactr/vocos-mel-24khz",
        audio_cfg: AudioConfig | None = None,
        device: str | torch.device = "cpu",
    ) -> "VocosVocoder":
        import vocos

        model = vocos.Vocos.from_pretrained(repo_id)
        model = model.to(device)
        model.eval()
        return cls(model, audio_cfg=audio_cfg)

    @torch.inference_mode()
    def decode(self, mel: torch.Tensor, is_normalized: bool = True) -> torch.Tensor:
        """Decode mel spectrogram [n_mels, T] or [B, n_mels, T] to waveform."""
        squeeze = False
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)
            squeeze = True

        if is_normalized and self.audio_cfg is not None:
            mel = mel * self.audio_cfg.mel_std + self.audio_cfg.mel_mean

        param = next(self.vocos.parameters(), None)
        if param is not None:
            mel = mel.to(device=param.device, dtype=torch.float32)
        else:
            mel = mel.float()

        wav = self.vocos.decode(mel)
        if squeeze:
            wav = wav.squeeze(0)
        return wav
