#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import random
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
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
from torch.utils.data import DataLoader, Subset

from matcha_dit.bert import ModernBERTFeatureExtractor, default_bert_model_id
from matcha_dit.config import (
    AudioConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from matcha_dit.dataset import (
    JSUTDataset,
    LJSpeechDataset,
    MultiSpeakerManifestDataset,
    SyntheticTTSDataset,
    build_speaker_balanced_sampler,
    tts_collate_fn,
)
from matcha_dit.model import MatchaDiT
from matcha_dit.text import create_tokenizer
from matcha_dit.vocoder import VocosVocoder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Matcha-DiT TTS model")
    parser.add_argument(
        "--data-dir", type=str, default="data/LJSpeech-1.1",
        help="Directory containing LJSpeech metadata.csv and wavs/ or JSUT subsets",
    )
    parser.add_argument(
        "--dataset", type=str, choices=["ljspeech", "jsut", "manifest"],
        default="ljspeech",
        help="Dataset format to train on",
    )
    parser.add_argument(
        "--manifest-path", type=str, default=None,
        help="Path to unified multi-speaker manifest (utt_id|speaker|wav|text)",
    )
    parser.add_argument(
        "--speaker-balance-power", type=float, default=0.5,
        help="Speaker-balanced sampling power (0.5 = square-root balanced)",
    )
    parser.add_argument(
        "--lang", type=str, choices=["en", "ja"], default=None,
        help="Text frontend language (defaults to ja for jsut, en otherwise)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory for config, checkpoints and samples",
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use SyntheticTTSDataset for fast CPU/GPU smoke tests",
    )
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--reset-scheduler", action="store_true",
        help="Reset LR scheduler when resuming from a checkpoint for continued training",
    )
    parser.add_argument("--save-interval", type=int, default=2000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--val-split", type=float, default=0.0,
        help="Fraction of dataset held out for validation (e.g. 0.05)",
    )
    parser.add_argument(
        "--early-stop-patience", type=int, default=0,
        help=(
            "Stop training if val_loss does not improve for this many "
            "eval_interval checks (0 disables early stopping)"
        ),
    )
    parser.add_argument(
        "--ema-decay", type=float, default=0.999,
        help="Decay factor for exponential moving average of model weights",
    )
    parser.add_argument(
        "--cache-dir", type=str, default=None,
        help="Directory for cached precomputed mel spectrograms",
    )
    parser.add_argument("--dit-layers", type=int, default=None)
    parser.add_argument("--dit-dim", type=int, default=None)
    parser.add_argument("--encoder-layers", type=int, default=None)
    parser.add_argument(
        "--no-diff-attn", action="store_true",
        help="Disable Differential Attention and use standard RoPE attention",
    )
    parser.add_argument(
        "--no-qk-norm", action="store_true",
        help="Disable per-head RMSNorm on Q and K before RoPE",
    )
    parser.add_argument(
        "--no-bert", action="store_true",
        help="Disable ModernBERT semantic/emotion conditioning",
    )
    parser.add_argument(
        "--bert-cache-dir", type=str, default=None,
        help="Directory for cached precomputed ModernBERT features",
    )
    parser.add_argument("--mel-mean", type=float, default=None)
    parser.add_argument("--mel-std", type=float, default=None)
    parser.add_argument(
        "--eval-vocoder", action="store_true",
        help="Generate sample mel/audio during evaluation (downloads Vocos)",
    )
    return parser


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _apply_model_overrides(cfg: ModelConfig, args: argparse.Namespace) -> None:
    if args.dit_layers is not None:
        cfg.dit_layers = int(args.dit_layers)
    if args.dit_dim is not None:
        cfg.dit_dim = int(args.dit_dim)
        # Keep the head count compatible with the overridden dimension.
        max_heads = min(cfg.dit_heads, cfg.dit_dim)
        for heads in range(max_heads, 0, -1):
            if cfg.dit_dim % heads == 0:
                cfg.dit_heads = heads
                break
    if args.encoder_layers is not None:
        cfg.encoder_layers = int(args.encoder_layers)
    if getattr(args, "no_diff_attn", False):
        cfg.use_diff_attn = False
    if getattr(args, "no_qk_norm", False):
        cfg.use_qk_norm = False
    if getattr(args, "no_bert", False):
        cfg.use_bert = False


def _config_from_checkpoint(raw: Any) -> ExperimentConfig | None:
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


def _load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint {path} must be a dict, got {type(ckpt)}")
    return ckpt


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    max_steps = max(1, int(max_steps))
    warmup_steps = max(1, min(int(warmup_steps), max_steps))
    decay_steps = max(1, max_steps - warmup_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _scalar(losses: dict[str, Any], key: str) -> float:
    value = losses.get(key, 0.0)
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().cpu().item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _checkpoint_payload(
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: ExperimentConfig,
    ema_model: torch.nn.Module | None = None,
) -> dict[str, Any]:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": int(step),
        "config": asdict(config),
    }
    if ema_model is not None:
        payload["ema_model"] = ema_model.state_dict()
    return payload


def _save_checkpoint(
    output_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: ExperimentConfig,
    ema_model: torch.nn.Module | None = None,
) -> None:
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = _checkpoint_payload(
        step, model, optimizer, scheduler, config, ema_model=ema_model
    )
    step_path = ckpt_dir / f"step_{step}.pt"
    latest_path = ckpt_dir / "latest.pt"
    torch.save(payload, step_path)
    shutil.copyfile(step_path, latest_path)


def _evaluate_val_loss(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    totals = {"loss": 0.0, "diff_loss": 0.0, "prior_loss": 0.0, "dur_loss": 0.0}
    total_batches = 0
    try:
        with torch.no_grad():
            # Fork the RNG and reset the seed so diff_loss timestep/noise
            # sampling is deterministic across validation evaluations.
            fork_devices = [device] if device.type == "cuda" else None
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(0)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(0)
                for batch in val_loader:
                    text_ids = batch["text_ids"].to(device, non_blocking=True)
                    text_lengths = batch["text_lengths"].to(device, non_blocking=True)
                    mel = batch["mel"].to(device, non_blocking=True)
                    mel_lengths = batch["mel_lengths"].to(device, non_blocking=True)
                    bert_feat = batch.get("bert_feat")
                    if bert_feat is not None:
                        bert_feat = bert_feat.to(device, non_blocking=True)
                    speaker_ids = batch.get("speaker_ids")
                    if speaker_ids is not None:
                        speaker_ids = speaker_ids.to(device, non_blocking=True)
                    batch_size = int(text_ids.shape[0])
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=amp_dtype)
                        if amp_enabled
                        else nullcontext()
                    )
                    with amp_ctx:
                        losses = model.compute_loss(
                            text_ids=text_ids,
                            text_lengths=text_lengths,
                            mel=mel,
                            mel_lengths=mel_lengths,
                            bert_feat=bert_feat,
                            speaker_ids=speaker_ids,
                        )
                    for key in totals:
                        totals[key] += _scalar(losses, key) * batch_size
                    total_batches += batch_size
        if total_batches > 0:
            return {key: value / total_batches for key, value in totals.items()}
        return totals
    finally:
        model.train(was_training)


def _extract_mel(out: dict[str, Any]) -> torch.Tensor:
    mel = out["mel"]
    if isinstance(mel, torch.Tensor):
        mel = mel.detach()
        if mel.dim() == 3:
            mel = mel[0]
        if mel.dim() == 1:
            mel = mel.unsqueeze(0)
        mel = mel.float()
    else:
        mel = torch.as_tensor(mel, dtype=torch.float32)
        if mel.dim() == 3:
            mel = mel[0]
    return mel


def _trim_mel(mel: torch.Tensor, mel_lengths: Any) -> torch.Tensor:
    if mel_lengths is None:
        return mel
    try:
        if isinstance(mel_lengths, torch.Tensor):
            if mel_lengths.numel() == 0:
                return mel
            length = int(mel_lengths.reshape(-1)[0].item())
        elif isinstance(mel_lengths, (list, tuple)):
            if not mel_lengths:
                return mel
            length = int(mel_lengths[0])
        else:
            length = int(mel_lengths)
        if 0 < length <= mel.shape[-1]:
            mel = mel[..., :length]
    except (TypeError, ValueError, IndexError):
        pass
    return mel


@torch.no_grad()
def _generate_eval_sample(
    model: MatchaDiT,
    vocoder: VocosVocoder,
    tokenizer: Any,
    device: torch.device,
    sample_rate: int,
    step: int,
    output_dir: Path,
    cfg_drop_scale: float = 1.5,
    language: str = "en",
    bert_extractor: ModernBERTFeatureExtractor | None = None,
) -> None:
    if language == "ja":
        sample_text = "水をマレーシアから買わなくてはならないのです。"
    else:
        sample_text = "The quick brown fox jumps over the lazy dog."
    ids = tokenizer.encode(sample_text, add_blank=True)
    text_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    text_lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)

    bert_feat = None
    if model.cfg.use_bert and bert_extractor is not None:
        bert_feat = bert_extractor.extract(
            sample_text, target_len=len(ids)
        ).to(device).unsqueeze(0)

    was_training = model.training
    model.eval()
    try:
        out = model.synthesize(
            text_ids,
            text_lengths,
            n_timesteps=10,
            temperature=0.667,
            length_scale=1.0,
            cfg_scale=cfg_drop_scale,
            solver="midpoint",
            bert_feat=bert_feat,
        )
    finally:
        model.train(was_training)

    mel = _trim_mel(_extract_mel(out), out.get("mel_lengths"))
    wav = vocoder.decode(mel.to(device), is_normalized=True)
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().float().cpu()
    else:
        wav = torch.as_tensor(wav, dtype=torch.float32)
    if wav.dim() > 1:
        wav = wav.reshape(-1)
    wav_np = np.clip(wav.numpy(), -1.0, 1.0)

    sample_dir = output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(sample_dir / f"step_{step}.wav"), wav_np, sample_rate)
    torch.save(mel.cpu(), sample_dir / f"step_{step}_mel.pt")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lang = args.lang
    if lang is None:
        lang = "ja" if args.dataset == "jsut" else "en"
    tokenizer = create_tokenizer(lang)

    audio_cfg = AudioConfig()
    if args.mel_mean is not None:
        audio_cfg.mel_mean = float(args.mel_mean)
    if args.mel_std is not None:
        audio_cfg.mel_std = float(args.mel_std)
    model_cfg = ModelConfig(vocab_size=tokenizer.vocab_size)
    model_cfg.language = lang
    _apply_model_overrides(model_cfg, args)
    if model_cfg.use_bert and args.bert_cache_dir:
        first_bert = next(Path(args.bert_cache_dir).glob("*.pt"), None)
        if first_bert is not None:
            sample_feat = torch.load(first_bert, map_location="cpu", weights_only=True)
            model_cfg.bert_dim = int(sample_feat.shape[0])

    train_cfg = TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        max_steps=args.max_steps,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        mixed_precision=args.mixed_precision,
        seed=args.seed,
    )

    checkpoint: dict[str, Any] | None = None
    if args.resume:
        checkpoint = _load_checkpoint(args.resume, device)
        resume_cfg = _config_from_checkpoint(checkpoint.get("config"))
        if resume_cfg is not None:
            audio_cfg = resume_cfg.audio
            model_cfg = resume_cfg.model
            _apply_model_overrides(model_cfg, args)
        model_cfg.vocab_size = tokenizer.vocab_size
        model_cfg.language = lang

    if args.synthetic:
        dataset = SyntheticTTSDataset(
            num_samples=args.max_samples if args.max_samples is not None else 64,
            vocab_size=model_cfg.vocab_size,
            n_mels=audio_cfg.n_mels,
            seed=args.seed,
        )
    elif args.dataset == "jsut":
        dataset = JSUTDataset(
            data_dir=args.data_dir,
            audio_cfg=audio_cfg,
            tokenizer=tokenizer,
            max_mel_len=train_cfg.max_mel_len,
            max_samples=args.max_samples,
            cache_dir=args.cache_dir,
            bert_cache_dir=args.bert_cache_dir,
        )
    elif args.dataset == "manifest":
        if args.manifest_path is None:
            raise ValueError(
                "--manifest-path is required when --dataset manifest"
            )
        dataset = MultiSpeakerManifestDataset(
            manifest_path=args.manifest_path,
            audio_cfg=audio_cfg,
            tokenizer=tokenizer,
            max_mel_len=train_cfg.max_mel_len,
            max_samples=args.max_samples,
            cache_dir=args.cache_dir,
            bert_cache_dir=args.bert_cache_dir,
        )
        model_cfg.num_speakers = len(dataset.speaker_names)
        model_cfg.speaker_names = list(dataset.speaker_names)
    else:
        dataset = LJSpeechDataset(
            data_dir=args.data_dir,
            audio_cfg=audio_cfg,
            tokenizer=tokenizer,
            max_mel_len=train_cfg.max_mel_len,
            max_samples=args.max_samples,
            cache_dir=args.cache_dir,
            bert_cache_dir=args.bert_cache_dir,
        )
    if len(dataset) == 0:
        raise RuntimeError("Dataset is empty; check --data-dir or use --synthetic")

    config = ExperimentConfig(audio=audio_cfg, model=model_cfg, train=train_cfg)
    config.save_json(output_dir / "config.json")

    val_loader: DataLoader | None = None
    train_dataset = dataset
    if args.val_split > 0.0 and len(dataset) >= 10:
        generator = torch.Generator().manual_seed(args.seed)
        perm = torch.randperm(len(dataset), generator=generator)
        n_val = max(1, int(len(dataset) * args.val_split))
        n_val = min(n_val, len(dataset) - 1)
        val_indices = perm[:n_val].tolist()
        train_indices = perm[n_val:].tolist()
        train_dataset = Subset(dataset, train_indices)
        val_subset = Subset(dataset, val_indices)
        val_loader = DataLoader(
            val_subset,
            batch_size=min(args.batch_size, len(val_subset)),
            shuffle=False,
            collate_fn=tts_collate_fn,
            num_workers=0,
        )

    train_sampler = None
    if args.dataset == "manifest" and not args.synthetic:
        if isinstance(train_dataset, Subset):
            train_speaker_ids = [
                dataset.speaker_ids[int(i)] for i in train_dataset.indices
            ]
        else:
            train_speaker_ids = list(dataset.speaker_ids)
        train_sampler = build_speaker_balanced_sampler(
            train_speaker_ids, power=args.speaker_balance_power
        )

    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=tts_collate_fn,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    model = MatchaDiT(model_cfg).to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=train_cfg.weight_decay,
    )
    warmup_steps = min(
        train_cfg.warmup_steps, max(1, args.max_steps // 10)
    )
    scheduler = _build_scheduler(optimizer, warmup_steps, args.max_steps)

    start_step = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint and checkpoint["optimizer"] is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint.get("step", 0))
        if args.reset_scheduler:
            for group in optimizer.param_groups:
                group["lr"] = args.lr
                group["initial_lr"] = args.lr
            remaining_steps = max(1, args.max_steps - start_step)
            warmup_steps = min(500, max(1, remaining_steps // 10))
            scheduler = _build_scheduler(optimizer, warmup_steps, remaining_steps)
        elif "scheduler" in checkpoint and checkpoint["scheduler"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])

    ema_model = copy.deepcopy(model).eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)
    if checkpoint is not None:
        ema_state = checkpoint.get("ema_model")
        if ema_state is not None:
            ema_model.load_state_dict(ema_state)

    effective_mp = args.mixed_precision
    if device.type == "cuda" and effective_mp == "bf16" and not torch.cuda.is_bf16_supported():
        print(
            "Warning: GPU does not natively support bf16; falling back to fp16.",
            flush=True,
        )
        effective_mp = "fp16"

    amp_enabled = device.type == "cuda" and effective_mp != "no"
    if amp_enabled:
        amp_dtype = torch.bfloat16 if effective_mp == "bf16" else torch.float16
    else:
        amp_dtype = torch.float32
    use_scaler = amp_enabled and effective_mp == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    eval_vocoder_enabled = bool(args.eval_vocoder)
    vocoder: VocosVocoder | None = None
    bert_extractor: ModernBERTFeatureExtractor | None = None

    print(
        f"Training on {device} | amp={effective_mp if amp_enabled else 'no'} "
        f"| steps={start_step}->{args.max_steps} | samples={len(dataset)}",
        flush=True,
    )

    data_iter = iter(loader)
    last_log_step = start_step
    last_log_time = time.perf_counter()
    best_val_loss = float("inf")
    no_improve_count = 0
    consecutive_non_finite = 0

    for step in range(start_step + 1, args.max_steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        text_ids = batch["text_ids"].to(device, non_blocking=True)
        text_lengths = batch["text_lengths"].to(device, non_blocking=True)
        mel = batch["mel"].to(device, non_blocking=True)
        mel_lengths = batch["mel_lengths"].to(device, non_blocking=True)
        bert_feat = batch.get("bert_feat")
        if bert_feat is not None:
            bert_feat = bert_feat.to(device, non_blocking=True)
        speaker_ids = batch.get("speaker_ids")
        if speaker_ids is not None:
            speaker_ids = speaker_ids.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if amp_enabled
            else nullcontext()
        )
        with amp_ctx:
            losses = model.compute_loss(
                text_ids=text_ids,
                text_lengths=text_lengths,
                mel=mel,
                mel_lengths=mel_lengths,
                bert_feat=bert_feat,
                speaker_ids=speaker_ids,
            )
            loss = losses["loss"]

        if not torch.isfinite(loss):
            consecutive_non_finite += 1
            print(
                f"Warning: non-finite loss at step {step} "
                f"({consecutive_non_finite}/10); skipping optimizer step.",
                flush=True,
            )
            optimizer.zero_grad(set_to_none=True)
            if consecutive_non_finite >= 10:
                print("Aborting training due to repeated non-finite loss.", flush=True)
                break
            continue

        if scaler is not None:
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
                stepped = True
            else:
                stepped = False
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), train_cfg.grad_clip
            )
            if torch.isfinite(grad_norm):
                optimizer.step()
                scheduler.step()
                stepped = True
                consecutive_non_finite = 0
            else:
                consecutive_non_finite += 1
                print(
                    f"Warning: non-finite grad_norm at step {step} "
                    f"({consecutive_non_finite}/10); skipping optimizer step.",
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                stepped = False
                if consecutive_non_finite >= 10:
                    print("Aborting training due to repeated non-finite gradients.", flush=True)
                    break

        if stepped:
            ema_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for ema_param, param in zip(
                    ema_model.parameters(), model.parameters()
                ):
                    ema_param.mul_(ema_decay).add_(
                        param.detach(), alpha=1.0 - ema_decay
                    )

        if args.log_interval > 0 and (
            step % args.log_interval == 0 or step == args.max_steps
        ):
            now = time.perf_counter()
            elapsed = max(now - last_log_time, 1e-9)
            steps_done = max(step - last_log_step, 1)
            steps_per_sec = steps_done / elapsed
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"step {step}/{args.max_steps} | "
                f"loss {_scalar(losses, 'loss'):.4f} | "
                f"diff {_scalar(losses, 'diff_loss'):.4f} | "
                f"prior {_scalar(losses, 'prior_loss'):.4f} | "
                f"dur {_scalar(losses, 'dur_loss'):.4f} | "
                f"lr {lr:.2e} | {steps_per_sec:.2f} steps/s",
                flush=True,
            )
            last_log_step = step
            last_log_time = now

        if args.eval_interval > 0 and step % args.eval_interval == 0:
            if eval_vocoder_enabled:
                try:
                    if vocoder is None:
                        vocoder = VocosVocoder.from_pretrained(
                            "charactr/vocos-mel-24khz",
                            audio_cfg=audio_cfg,
                            device=device,
                        )
                    if bert_extractor is None and model_cfg.use_bert:
                        bert_extractor = ModernBERTFeatureExtractor(
                            default_bert_model_id(lang, model_cfg),
                            device=device,
                        )
                    _generate_eval_sample(
                        ema_model,
                        vocoder,
                        tokenizer,
                        device,
                        audio_cfg.sample_rate,
                        step,
                        output_dir,
                        language=lang,
                        bert_extractor=bert_extractor,
                    )
                    print(f"Saved evaluation sample for step {step}", flush=True)
                except Exception as exc:  # pragma: no cover - depends on optional download
                    print(
                        f"Evaluation sample generation failed at step {step}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    eval_vocoder_enabled = False

        if val_loader is not None and (
            (args.eval_interval > 0 and step % args.eval_interval == 0)
            or step == args.max_steps
        ):
            val_metrics = _evaluate_val_loss(
                ema_model, val_loader, device, amp_enabled, amp_dtype
            )
            val_loss = val_metrics["loss"]
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve_count = 0
                ckpt_dir = output_dir / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                payload = _checkpoint_payload(
                    step, model, optimizer, scheduler, config,
                    ema_model=ema_model,
                )
                torch.save(payload, ckpt_dir / "best.pt")
            else:
                no_improve_count += 1
            print(
                f"val step {step} | val_loss {val_loss:.4f} | "
                f"val_diff {val_metrics['diff_loss']:.4f} | "
                f"val_prior {val_metrics['prior_loss']:.4f} | "
                f"val_dur {val_metrics['dur_loss']:.4f} | "
                f"best {best_val_loss:.4f}",
                flush=True,
            )
            if (
                args.early_stop_patience > 0
                and no_improve_count >= args.early_stop_patience
            ):
                print(
                    f"Early stopping at step {step}: val_loss did not improve "
                    f"for {no_improve_count} evaluations "
                    f"(best {best_val_loss:.4f})",
                    flush=True,
                )
                _save_checkpoint(
                    output_dir, step, model, optimizer, scheduler, config,
                    ema_model=ema_model,
                )
                print(f"Saved checkpoint at step {step}", flush=True)
                break

        if args.save_interval > 0 and (
            step % args.save_interval == 0 or step == args.max_steps
        ):
            _save_checkpoint(
                output_dir, step, model, optimizer, scheduler, config,
                ema_model=ema_model,
            )
            print(f"Saved checkpoint at step {step}", flush=True)


if __name__ == "__main__":
    main()
