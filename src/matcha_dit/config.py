from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AudioConfig:
    sample_rate: int = 24000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 100
    f_min: float = 0.0
    f_max: float | None = None
    mel_mean: float = -1.5
    mel_std: float = 2.0


@dataclass
class ModelConfig:
    vocab_size: int = 128
    n_mels: int = 100
    encoder_dim: int = 192
    encoder_layers: int = 6
    encoder_heads: int = 4
    encoder_ffn_dim: int = 768
    encoder_dropout: float = 0.1
    duration_predictor_channels: int = 256
    duration_predictor_kernel_size: int = 3
    duration_predictor_dropout: float = 0.2
    dit_dim: int = 384
    dit_layers: int = 8
    dit_heads: int = 6
    dit_mlp_ratio: float = 4.0
    dit_dropout: float = 0.1
    sigma_min: float = 1e-4
    cfg_drop_prob: float = 0.1
    language: str = "en"
    use_diff_attn: bool = True
    use_qk_norm: bool = True
    use_bert: bool = True
    bert_dim: int = 768
    bert_model_en: str = "answerdotai/ModernBERT-base"
    bert_model_ja: str = "sbintuitions/modernbert-ja-130m"
    num_speakers: int = 1
    speaker_emb_dim: int = 192
    speaker_names: list[str] = field(default_factory=list)


@dataclass
class TrainConfig:
    data_dir: str = "data/LJSpeech-1.1"
    output_dir: str = "outputs"
    batch_size: int = 16
    num_workers: int = 2
    lr: float = 2e-4
    weight_decay: float = 1e-2
    max_steps: int = 50000
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    log_interval: int = 50
    eval_interval: int = 1000
    save_interval: int = 2000
    mixed_precision: str = "bf16"
    seed: int = 42
    max_mel_len: int = 1000


@dataclass
class ExperimentConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> ExperimentConfig:
        data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        if "use_diff_attn" not in data["model"]:
            data["model"]["use_diff_attn"] = False
        if "use_qk_norm" not in data["model"]:
            data["model"]["use_qk_norm"] = False
        if "use_bert" not in data["model"]:
            data["model"]["use_bert"] = False
        return cls(
            audio=AudioConfig(**data["audio"]),
            model=ModelConfig(**data["model"]),
            train=TrainConfig(**data["train"]),
        )
