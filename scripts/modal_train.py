#!/usr/bin/env python3
"""Train Matcha-DiffDiT-ModernBERT-Vocos on JSUT with Modal GPU."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import modal

app = modal.App("matcha-dit-vocos")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "curl", "unzip", "ffmpeg", "libsndfile1", "cmake", "g++",
    )
    .pip_install(
        "torch",
        "torchaudio",
        "vocos",
        "numpy",
        "scipy",
        "soundfile",
        "tqdm",
        "numba",
        "einops",
        "transformers",
        "sentencepiece",
        "pyopenjtalk",
        "accelerate",
    )
    .add_local_dir("src", remote_path="/root/ttsai/src")
    .add_local_dir("scripts", remote_path="/root/ttsai/scripts")
)

vol = modal.Volume.from_name("ttsai-vol", create_if_missing=True)

JSUT_URLS = (
    "https://ss-takashi.jp/corpus/jsut_ver1.1.zip",
    "http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip",
)

TEST_SENTENCES = (
    ("v2_neutral", "明日の会議は午後三時から始まります。"),
    ("v2_happy", "やったー！今日は本当に楽しい一日でした！"),
    ("v2_sad", "大切な友達に会えなくて、とても悲しい気持ちです。"),
    ("v2_question", "あなたは明日のパーティーに参加しますか？"),
)


def _has_jsut_layout(path: Path) -> bool:
    if (path / "transcript_utf8.txt").exists() and (path / "wav").is_dir():
        return True
    if not path.is_dir():
        return False
    for child in path.iterdir():
        if (
            child.is_dir()
            and (child / "transcript_utf8.txt").exists()
            and (child / "wav").is_dir()
        ):
            return True
    return False


def _download_file(url: str, dest: Path) -> bool:
    tmp = dest.with_name(dest.name + ".part")
    if tmp.exists():
        tmp.unlink()
    print(f"Downloading {url} ...", flush=True)
    proc = subprocess.run(
        [
            "curl",
            "-L",
            "--fail",
            "--retry",
            "3",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "-o",
            str(tmp),
            url,
        ],
        capture_output=True,
        text=True,
    )
    if (
        proc.returncode == 0
        and tmp.exists()
        and tmp.stat().st_size > 0
    ):
        tmp.replace(dest)
        print(
            f"Downloaded {dest} ({dest.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        return True
    print(
        f"Download failed for {url}: {proc.stderr.strip()[-500:]}",
        flush=True,
    )
    if tmp.exists():
        tmp.unlink()
    return False


def _extract_jsut(zip_path: Path, dest: Path) -> None:
    staging = dest.parent / f".{dest.name}_extract"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} ...", flush=True)
    try:
        proc = subprocess.run(
            ["unzip", "-q", "-o", str(zip_path), "-d", str(staging)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"unzip failed ({proc.returncode}): {proc.stderr.strip()[-500:]}"
            )
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(staging)

    entries = [
        p for p in staging.iterdir() if p.name != "__MACOSX"
    ]
    src = staging
    if (staging / "jsut_ver1.1").is_dir():
        src = staging / "jsut_ver1.1"
    elif len(entries) == 1 and entries[0].is_dir():
        src = entries[0]

    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src == staging:
        shutil.move(str(staging), str(dest))
    else:
        shutil.move(str(src), str(dest))
        if staging.exists():
            shutil.rmtree(staging)

    if not _has_jsut_layout(dest):
        raise RuntimeError(f"Extracted JSUT data not found in {dest}")
    if zip_path.exists():
        zip_path.unlink()
    print(f"Extracted JSUT to {dest}", flush=True)


def _count_pt_files(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in path.glob("*.pt"))


@app.function(
    image=image,
    gpu="L4",
    volumes={"/vol": vol},
    timeout=60 * 60 * 6,
)
def train_jsut_diffdit_bert(
    max_steps: int = 20000,
    batch_size: int = 32,
    lr: float = 4e-4,
    val_split: float = 0.05,
    patience: int = 5,
    run_name: str = "jsut_diffdit_bert",
    reset_scheduler: bool = False,
    resume_from: str = "latest.pt",
):
    for path in ("/root/ttsai/src", "/root/ttsai/scripts"):
        if path not in sys.path:
            sys.path.insert(0, path)

    import torch

    from matcha_dit.bert import ModernBERTFeatureExtractor
    from matcha_dit.config import AudioConfig
    from matcha_dit.dataset import _load_jsut_items, precompute_jsut_mels
    from matcha_dit.text import create_tokenizer
    import infer
    import train

    data_root = Path("/vol/data")
    jsut_dir = data_root / "jsut_ver1.1"
    mel_cache_dir = data_root / "jsut_mel_cache"
    mel_stats_path = data_root / "jsut_mel_stats.json"
    bert_cache_dir = data_root / "jsut_bert_cache"
    output_dir = Path("/vol/outputs") / run_name
    samples_dir = output_dir / "samples"

    # 1. Download and extract JSUT v1.1.
    if not _has_jsut_layout(jsut_dir):
        data_root.mkdir(parents=True, exist_ok=True)
        zip_path = data_root / "jsut_ver1.1.zip"
        if not (zip_path.exists() and zip_path.stat().st_size > 0):
            downloaded = False
            for url in JSUT_URLS:
                if _download_file(url, zip_path):
                    downloaded = True
                    break
            if not downloaded:
                raise RuntimeError("Failed to download JSUT v1.1 from all mirrors")
        _extract_jsut(zip_path, jsut_dir)
    else:
        print(f"JSUT already present at {jsut_dir}", flush=True)

    # 2. Precompute normalized mel cache and dataset statistics.
    audio_cfg = AudioConfig()
    mel_mean = float(audio_cfg.mel_mean)
    mel_std = float(audio_cfg.mel_std)
    if mel_stats_path.exists():
        stats = json.loads(mel_stats_path.read_text(encoding="utf-8"))
        mel_mean = float(stats.get("mean", mel_mean))
        mel_std = float(stats.get("std", mel_std))

    mel_count = _count_pt_files(mel_cache_dir)
    if mel_count < 7000:
        print(
            f"Precomputing JSUT mel cache (found {mel_count} .pt files) ...",
            flush=True,
        )
        mel_mean, mel_std = precompute_jsut_mels(
            jsut_dir,
            mel_cache_dir,
            audio_cfg,
            device="cuda",
        )
        mel_stats_path.write_text(
            json.dumps({"mean": mel_mean, "std": mel_std}, indent=2),
            encoding="utf-8",
        )
        print(
            f"Saved mel stats: mean={mel_mean:.6f} std={mel_std:.6f}",
            flush=True,
        )
        vol.commit()
    else:
        print(
            f"Using existing mel cache ({mel_count} .pt files): "
            f"mean={mel_mean:.6f} std={mel_std:.6f}",
            flush=True,
        )

    # 3. Precompute ModernBERT features for all JSUT items.
    bert_count = _count_pt_files(bert_cache_dir)
    if bert_count < 7000:
        print(
            f"Precomputing JSUT ModernBERT cache "
            f"(found {bert_count} .pt files) ...",
            flush=True,
        )
        bert_cache_dir.mkdir(parents=True, exist_ok=True)
        items = _load_jsut_items(jsut_dir)
        tokenizer = create_tokenizer("ja")
        extractor = ModernBERTFeatureExtractor(
            "sbintuitions/modernbert-ja-130m",
            device="cuda",
            dtype=torch.float16,
        )
        total = len(items)
        for index, (utt_id, text, _wav_path) in enumerate(items, start=1):
            out_path = bert_cache_dir / f"{utt_id}.pt"
            if not out_path.exists():
                target_len = len(tokenizer.encode(text, add_blank=True))
                feat = extractor.extract(text, target_len=target_len)
                torch.save(feat.to(torch.float16), out_path)
            if index % 1000 == 0 or index == total:
                print(
                    f"[bert] {index}/{total} items processed",
                    flush=True,
                )
        vol.commit()
    else:
        print(
            f"Using existing ModernBERT cache ({bert_count} .pt files)",
            flush=True,
        )

    # 4. Train.
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "checkpoints" / "latest.pt"
    resume_path = output_dir / "checkpoints" / resume_from
    train_args = [
        "--dataset", "jsut",
        "--lang", "ja",
        "--data-dir", str(jsut_dir),
        "--cache-dir", str(mel_cache_dir),
        "--bert-cache-dir", str(bert_cache_dir),
        "--output-dir", str(output_dir),
        "--mel-mean", str(mel_mean),
        "--mel-std", str(mel_std),
        "--val-split", str(val_split),
        "--early-stop-patience", str(patience),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--max-steps", str(max_steps),
        "--num-workers", "4",
        "--mixed-precision", "bf16",
        "--ema-decay", "0.999",
        "--log-interval", "250",
        "--eval-interval", "1000",
        "--save-interval", "2000",
        "--eval-vocoder",
    ]
    if resume_path.exists():
        print(f"Resuming from {resume_path}", flush=True)
        train_args.extend(["--resume", str(resume_path)])
        if reset_scheduler:
            train_args.append("--reset-scheduler")

    print(f"Starting training: {' '.join(train_args)}", flush=True)
    train.main(train_args)
    vol.commit()

    # 5. Synthesize expressive Japanese test sentences.
    best_path = output_dir / "checkpoints" / "best.pt"
    checkpoint_path = best_path if best_path.exists() else latest_path
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {best_path} or {latest_path}"
        )

    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_paths: list[str] = []
    for name, text in TEST_SENTENCES:
        sample_path = samples_dir / f"{name}.wav"
        infer.main(
            [
                "--checkpoint", str(checkpoint_path),
                "--text", text,
                "--output", str(sample_path),
                "--n-timesteps", "20",
                "--cfg-scale", "1.5",
                "--temperature", "0.667",
                "--solver", "midpoint",
            ]
        )
        sample_paths.append(str(sample_path))

    vol.commit()

    return {
        "run_name": run_name,
        "output_dir": str(output_dir),
        "checkpoint": str(checkpoint_path),
        "samples": sample_paths,
        "mel_mean": float(mel_mean),
        "mel_std": float(mel_std),
        "mel_cache_files": _count_pt_files(mel_cache_dir),
        "bert_cache_files": _count_pt_files(bert_cache_dir),
        "max_steps": int(max_steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "val_split": float(val_split),
        "patience": int(patience),
    }


@app.local_entrypoint()
def main(
    max_steps: int = 20000,
    batch_size: int = 32,
    lr: float = 4e-4,
    val_split: float = 0.05,
    patience: int = 5,
    run_name: str = "jsut_diffdit_bert",
    reset_scheduler: bool = False,
    resume_from: str = "latest.pt",
):
    result = train_jsut_diffdit_bert.remote(
        max_steps=max_steps,
        batch_size=batch_size,
        lr=lr,
        val_split=val_split,
        patience=patience,
        run_name=run_name,
        reset_scheduler=reset_scheduler,
        resume_from=resume_from,
    )
    print(result)
    return result
