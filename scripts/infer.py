#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Make the source tree importable when running from a checkout.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import soundfile as sf
import torch

from matcha_dit.bert import ModernBERTFeatureExtractor, default_bert_model_id
from matcha_dit.config import (
    AudioConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from matcha_dit.model import MatchaDiT
from matcha_dit.text import create_tokenizer
from matcha_dit.vocoder import VocosVocoder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthesize speech with Matcha-DiT")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--output", type=str, default="output.wav")
    parser.add_argument("--n-timesteps", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.667)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument(
        "--solver", choices=["euler", "midpoint"], default="midpoint"
    )
    parser.add_argument("--speaker-id", type=int, default=0)
    parser.add_argument(
        "--speaker-name", type=str, default=None,
        help="Speaker name resolved against config.model.speaker_names",
    )
    parser.add_argument("--vocos-repo", type=str, default="charactr/vocos-mel-24khz")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--no-ema", action="store_true", default=False,
        help="Use raw model weights instead of EMA weights when available",
    )
    return parser


def _config_from_raw(raw: Any) -> ExperimentConfig | None:
    if isinstance(raw, ExperimentConfig):
        return raw
    if isinstance(raw, dict):
        try:
            model_raw = raw.get("model", {})
            if isinstance(model_raw, dict) and "use_diff_attn" not in model_raw:
                model_raw = {**model_raw, "use_diff_attn": False}
            if isinstance(model_raw, dict) and "use_qk_norm" not in model_raw:
                model_raw = {**model_raw, "use_qk_norm": False}
            if isinstance(model_raw, dict) and "use_bert" not in model_raw:
                model_raw = {**model_raw, "use_bert": False}
            return ExperimentConfig(
                audio=AudioConfig(**raw.get("audio", {})),
                model=ModelConfig(**model_raw),
                train=TrainConfig(**raw.get("train", {})),
            )
        except TypeError:
            return None
    return None


def _load_config(checkpoint: dict[str, Any], ckpt_path: Path) -> ExperimentConfig:
    cfg = _config_from_raw(checkpoint.get("config"))
    if cfg is not None:
        return cfg

    candidates = [
        ckpt_path.parent / "config.json",
        ckpt_path.parent.parent / "config.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return ExperimentConfig.load_json(candidate)
    raise FileNotFoundError(
        "Could not find ExperimentConfig in checkpoint or sibling config.json"
    )


def _extract_state_dict(
    checkpoint: dict[str, Any], use_ema: bool = True
) -> dict[str, Any]:
    keys = ["model", "model_state_dict", "state_dict"]
    if use_ema:
        keys = ["ema_model", *keys]
    for key in keys:
        value = checkpoint.get(key)
        if isinstance(value, dict):
            state = value
            break
    else:
        state = checkpoint

    cleaned: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(key, str) and key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value
    return cleaned


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _extract_mel(out: dict[str, Any]) -> torch.Tensor:
    mel = out["mel"]
    if isinstance(mel, torch.Tensor):
        mel = mel.detach()
        if mel.dim() == 3:
            mel = mel[0]
        if mel.dim() == 1:
            mel = mel.unsqueeze(0)
        mel = mel.float().cpu()
    else:
        mel = torch.as_tensor(mel, dtype=torch.float32)
        if mel.dim() == 3:
            mel = mel[0]
        mel = mel.cpu()

    mel_lengths = out.get("mel_lengths")
    if mel_lengths is not None:
        try:
            if isinstance(mel_lengths, torch.Tensor):
                length = (
                    int(mel_lengths.reshape(-1)[0].item())
                    if mel_lengths.numel() > 0
                    else mel.shape[-1]
                )
            elif isinstance(mel_lengths, (list, tuple)):
                length = int(mel_lengths[0]) if mel_lengths else mel.shape[-1]
            else:
                length = int(mel_lengths)
            if 0 < length <= mel.shape[-1]:
                mel = mel[..., :length]
        except (TypeError, ValueError, IndexError):
            pass
    return mel


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    ckpt_path = Path(args.checkpoint)
    device = _resolve_device(args.device)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Checkpoint must be a dict, got {type(checkpoint)}"
        )
    config = _load_config(checkpoint, ckpt_path)

    tokenizer = create_tokenizer(getattr(config.model, "language", "en"))
    model = MatchaDiT(config.model)
    model.load_state_dict(
        _extract_state_dict(checkpoint, use_ema=not args.no_ema)
    )
    model.to(device)
    model.eval()

    speaker_id = int(args.speaker_id)
    if args.speaker_name is not None:
        speaker_names = getattr(config.model, "speaker_names", []) or []
        if args.speaker_name not in speaker_names:
            raise ValueError(
                f"Unknown speaker {args.speaker_name!r}; "
                f"available speakers: {speaker_names}"
            )
        speaker_id = speaker_names.index(args.speaker_name)
    speaker_ids = torch.tensor([speaker_id], dtype=torch.long, device=device)

    ids = tokenizer.encode(args.text, add_blank=True)
    text_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    text_lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)

    bert_feat = None
    if getattr(config.model, "use_bert", False):
        bert_extractor = ModernBERTFeatureExtractor(
            default_bert_model_id(
                getattr(config.model, "language", "en"), config.model
            ),
            device=device,
        )
        bert_feat = bert_extractor.extract(
            args.text, target_len=len(ids)
        ).to(device).unsqueeze(0)

    with torch.no_grad():
        out = model.synthesize(
            text_ids,
            text_lengths,
            n_timesteps=args.n_timesteps,
            temperature=args.temperature,
            length_scale=args.length_scale,
            cfg_scale=args.cfg_scale,
            solver=args.solver,
            bert_feat=bert_feat,
            speaker_ids=speaker_ids,
        )

    mel = _extract_mel(out)

    vocoder = VocosVocoder.from_pretrained(
        args.vocos_repo,
        audio_cfg=config.audio,
        device=device,
    )
    wav = vocoder.decode(mel.to(device), is_normalized=True)
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().float().cpu()
    else:
        wav = torch.as_tensor(wav, dtype=torch.float32)
    if wav.dim() > 1:
        wav = wav.reshape(-1)

    wav_np = np.clip(wav.numpy(), -1.0, 1.0)
    output_path = Path(args.output)
    if output_path.parent != Path(""):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), wav_np, config.audio.sample_rate)
    print(f"Saved {output_path} ({len(wav_np) / config.audio.sample_rate:.2f}s)")


if __name__ == "__main__":
    main()
