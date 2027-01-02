#!/usr/bin/env python3
"""Multi-speaker Japanese pretraining on Modal L4: JSUT + JVNV + Tsukuyomi-chan + Amitaro."""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import modal

app = modal.App("matcha-dit-vocos-multispeaker")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "unzip", "ffmpeg", "libsndfile1", "cmake", "g++")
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
        "datasets",
        "pytest",
    )
    .add_local_dir("src", remote_path="/root/ttsai/src")
    .add_local_dir("scripts", remote_path="/root/ttsai/scripts")
    .add_local_dir("tests", remote_path="/root/ttsai/tests")
)

vol = modal.Volume.from_name("ttsai-vol", create_if_missing=True)

TSUKUYOMI_URL = "https://tyc.rei-yumesaki.net/files/voice/tyc-corpus1.zip"
AMITARO_URLS = (
    ("normal", "https://amitaro.net/download/corpus/ITAcorpus_amitaro_2.2.zip"),
    ("runrun", "https://amitaro.net/download/corpus/ITAcorpus_amitaro_runrun.zip"),
    ("punsuka", "https://amitaro.net/download/corpus/ITAcorpus_amitaro_punsuka_1.0.zip"),
    ("yofukashi", "https://amitaro.net/download/corpus/ITAcorpus_amitaro_yofukashi_1.1.zip"),
    ("sasayaki", "https://amitaro.net/download/corpus/ITAcorpus_amitaro_sasayaki_A1.0.zip"),
)
ITA_TRANSCRIPT_URLS = (
    "https://raw.githubusercontent.com/mmorise/ita-corpus/main/recitation_transcript_utf8.txt",
    "https://raw.githubusercontent.com/mmorise/ita-corpus/main/emotion_transcript_utf8.txt",
)


def _download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    proc = subprocess.run(
        ["curl", "-sS", "-L", "--fail", "--retry", "3", "--connect-timeout", "30", "-o", str(tmp), url],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(dest)
        return True
    if tmp.exists():
        tmp.unlink()
    print(f"Warning: failed to download {url}: {proc.stderr.strip()[-300:]}", flush=True)
    return False


def _extract_zip_cp932(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if not (info.flag_bits & 0x800):
                try:
                    name = name.encode("cp437").decode("cp932")
                except Exception:
                    pass
            # Prevent path traversal
            rel = Path(*[p for p in Path(name).parts if p not in ("", ".", "..", "/")])
            if not str(rel) or "__MACOSX" in rel.parts:
                continue
            out = dest_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out.open("wb") as dst:
                dst.write(src.read())


def _clean_ja_text(text: str) -> str:
    text = text.strip()
    # ITA transcripts often have "漢字テキスト,カタカナ読み"; keep the kanji/kana text before comma
    if "," in text and len(text.split(",", 1)[0]) >= 2:
        left, right = text.split(",", 1)
        if re.fullmatch(r"[ァ-ヶー・、。！？\s]+", right.strip()):
            text = left.strip()
    text = re.sub(r"\s+", "", text)
    return text


def _prepare_jvnv(out_root: Path) -> list[tuple[str, str, str, str]]:
    """Download JVNV from HuggingFace, save 24kHz WAVs, and transcribe on GPU with litagin/anime-whisper."""
    import io
    import soundfile as sf
    import torch
    import torchaudio
    from datasets import Audio, load_dataset
    from transformers import pipeline

    jvnv_dir = out_root / "jvnv"
    manifest_cache = jvnv_dir / "rows.json"
    if manifest_cache.exists():
        rows = json.loads(manifest_cache.read_text(encoding="utf-8"))
        if len(rows) > 100:
            print(f"[JVNV] Reusing cached {len(rows)} utterances", flush=True)
            return [tuple(r) for r in rows]

    jvnv_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = jvnv_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    print("[JVNV] Loading asahi417/jvnv-emotional-speech-corpus ...", flush=True)
    ds_dict = load_dataset("asahi417/jvnv-emotional-speech-corpus")

    pending: list[tuple[str, str, str]] = []
    idx = 0
    for split_name, ds in ds_dict.items():
        ds = ds.cast_column("audio", Audio(decode=False))
        print(f"[JVNV] Split '{split_name}': {len(ds)} rows", flush=True)
        for ex in ds:
            idx += 1
            speaker = str(ex.get("speaker_id") or ex.get("speaker") or "F1").strip()
            audio_info = ex["audio"]
            raw_bytes = audio_info.get("bytes")
            if raw_bytes is not None:
                arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            elif audio_info.get("path"):
                arr, sr = sf.read(audio_info["path"], dtype="float32")
            else:
                continue
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            if sr != 24000:
                arr = torchaudio.functional.resample(
                    torch.from_numpy(arr), int(sr), 24000
                ).numpy()
                sr = 24000
            utt_id = f"jvnv_{speaker}_{idx:05d}"
            wav_path = wav_dir / f"{utt_id}.wav"
            if not wav_path.exists():
                sf.write(str(wav_path), arr, sr, subtype="PCM_16")
            pending.append((utt_id, f"jvnv_{speaker}", str(wav_path)))

    print(f"[JVNV] Transcribing {len(pending)} clips with litagin/anime-whisper on GPU...", flush=True)
    asr = pipeline(
        "automatic-speech-recognition",
        model="litagin/anime-whisper",
        dtype=torch.float16,
        device="cuda",
        batch_size=32,
    )
    gen_kwargs = {
        "language": "Japanese",
        "no_repeat_ngram_size": 0,
        "repetition_penalty": 1.0,
    }
    rows: list[tuple[str, str, str, str]] = []
    bs = 32
    for offset in range(0, len(pending), bs):
        chunk = pending[offset : offset + bs]
        outputs = asr([c[2] for c in chunk], generate_kwargs=gen_kwargs)
        if isinstance(outputs, dict):
            outputs = [outputs]
        for (utt_id, spk, wav_p), res in zip(chunk, outputs):
            raw_t = res.get("text", "") if isinstance(res, dict) else str(res)
            text = _clean_ja_text(raw_t)
            if len(text) < 2 or len(text) > 120:
                continue
            if re.search(r"(.{3,}?)\1{5,}", text):
                continue
            rows.append((utt_id, spk, wav_p, text))
        done = min(offset + bs, len(pending))
        if done % 320 == 0 or done == len(pending):
            print(f"[JVNV] Transcribed {done}/{len(pending)}, kept {len(rows)}", flush=True)

    del asr
    torch.cuda.empty_cache()
    manifest_cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"[JVNV] Prepared {len(rows)} utterances", flush=True)
    return rows


def _prepare_tsukuyomi(out_root: Path) -> list[tuple[str, str, str, str]]:
    """Download & parse Tsukuyomi-chan corpus Vol.1."""
    tyc_dir = out_root / "tsukuyomi"
    manifest_cache = tyc_dir / "rows.json"
    if manifest_cache.exists():
        rows = json.loads(manifest_cache.read_text(encoding="utf-8"))
        if len(rows) > 50:
            print(f"[Tsukuyomi] Reusing cached {len(rows)} utterances", flush=True)
            return [tuple(r) for r in rows]

    zip_path = tyc_dir / "tyc-corpus1.zip"
    if not zip_path.exists():
        if not _download(TSUKUYOMI_URL, zip_path):
            return []
    extract_dir = tyc_dir / "extracted"
    if not extract_dir.exists():
        _extract_zip_cp932(zip_path, extract_dir)
    if zip_path.exists():
        zip_path.unlink()

    # Map wav stem -> wav path
    wav_map: dict[str, Path] = {}
    for p in extract_dir.rglob("*.wav"):
        wav_map[p.stem] = p

    # Find transcript txt file
    transcripts: dict[str, str] = {}
    for txt in extract_dir.rglob("*.txt"):
        try:
            content = txt.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                content = txt.read_text(encoding="cp932")
            except Exception:
                continue
        for line in content.splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue
            uid, text = line.split(":", 1)
            uid = uid.strip()
            text = _clean_ja_text(text)
            if uid in wav_map and len(text) >= 2:
                transcripts[uid] = text

    rows: list[tuple[str, str, str, str]] = []
    for uid, text in sorted(transcripts.items()):
        rows.append((f"tsukuyomi_{uid}", "tsukuyomi", str(wav_map[uid]), text))

    manifest_cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"[Tsukuyomi] Prepared {len(rows)} utterances", flush=True)
    return rows


def _prepare_amitaro(out_root: Path) -> list[tuple[str, str, str, str]]:
    """Download & parse Amitaro ITA corpora (5 expressive styles) streaming from ZIPs to avoid long-filename OS errors."""
    import io
    import soundfile as sf
    import torch
    import torchaudio

    ami_dir = out_root / "amitaro"
    manifest_cache = ami_dir / "rows.json"
    if manifest_cache.exists():
        rows = json.loads(manifest_cache.read_text(encoding="utf-8"))
        if len(rows) > 100:
            print(f"[Amitaro] Reusing cached {len(rows)} utterances", flush=True)
            return [tuple(r) for r in rows]

    ami_dir.mkdir(parents=True, exist_ok=True)
    wav_out_dir = ami_dir / "wav_24k"
    wav_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load official ITA transcripts (RECITATION324_001..324, EMOTION100_001..100)
    ita_texts: dict[str, str] = {}
    for url in ITA_TRANSCRIPT_URLS:
        dst = ami_dir / Path(url).name
        if not dst.exists():
            _download(url, dst)
        if dst.exists():
            for line in dst.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if ":" not in line:
                    continue
                uid, text = line.split(":", 1)
                uid = uid.strip().upper()
                text = _clean_ja_text(text)
                if len(text) >= 2:
                    ita_texts[uid] = text
    print(f"[Amitaro] Loaded {len(ita_texts)} official ITA transcripts", flush=True)

    rows: list[tuple[str, str, str, str]] = []
    for style, url in AMITARO_URLS:
        zip_path = ami_dir / f"{style}.zip"
        if not zip_path.exists():
            if not _download(url, zip_path):
                continue

        style_count = 0
        seen_keys: set[str] = set()
        with zipfile.ZipFile(zip_path) as zf:
            entries: list[tuple[str, zipfile.ZipInfo]] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if not (info.flag_bits & 0x800):
                    try:
                        name = name.encode("cp437").decode("cp932")
                    except Exception:
                        pass
                if "__MACOSX" in name or not name.lower().endswith(".wav"):
                    continue
                entries.append((name, info))

            # Prefer 48k / 44.1k over 16k if both exist in the zip
            has_hi_sr = any("/48k/" in n.lower() or "/44k/" in n.lower() for n, _ in entries)
            for name, info in sorted(entries, key=lambda x: x[0]):
                if has_hi_sr and "/16k/" in name.lower():
                    continue
                stem = Path(name).stem
                stem_up = stem.upper()
                matched_key = None
                matched_text = None

                m = re.search(r"(EMOTION100_\d{3}|RECITATION324_\d{3})", stem_up)
                if m and m.group(1) in ita_texts:
                    matched_key = m.group(1)
                    matched_text = ita_texts[matched_key]
                else:
                    m_emo = re.search(r"EMO[A-Z]*?(\d{3})", stem_up)
                    m_rec = re.search(r"REC(?:ITATION)?[A-Z_]*?(\d{3})", stem_up)
                    if m_emo and f"EMOTION100_{m_emo.group(1)}" in ita_texts:
                        matched_key = f"EMOTION100_{m_emo.group(1)}"
                        matched_text = ita_texts[matched_key]
                    elif m_rec and f"RECITATION324_{m_rec.group(1)}" in ita_texts:
                        matched_key = f"RECITATION324_{m_rec.group(1)}"
                        matched_text = ita_texts[matched_key]
                    elif re.search(r"[ぁ-んァ-ヶ一-龥]", stem):
                        # Some Amitaro zips use the Japanese transcript itself as the wav filename
                        cand = _clean_ja_text(stem)
                        if 2 <= len(cand) <= 120:
                            matched_key = cand
                            matched_text = cand

                if not matched_text or matched_key in seen_keys:
                    continue
                seen_keys.add(matched_key)

                raw_bytes = zf.read(info)
                arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                if arr.ndim == 2:
                    arr = arr.mean(axis=1)
                if sr != 24000:
                    arr = torchaudio.functional.resample(
                        torch.from_numpy(arr), int(sr), 24000
                    ).numpy()
                utt_id = f"amitaro_{style}_{style_count:04d}"
                out_wav = wav_out_dir / f"{utt_id}.wav"
                sf.write(str(out_wav), arr, 24000, subtype="PCM_16")
                rows.append((utt_id, "amitaro", str(out_wav), matched_text))
                style_count += 1

        if zip_path.exists():
            zip_path.unlink()
        print(f"[Amitaro:{style}] Matched {style_count} utterances", flush=True)

    manifest_cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"[Amitaro] Total prepared {len(rows)} utterances", flush=True)
    return rows


@app.function(
    image=image,
    gpu="L4",
    volumes={"/vol": vol},
    timeout=60 * 60 * 6,
)
def train_multispeaker_ja(
    max_steps: int = 30000,
    batch_size: int = 32,
    lr: float = 4e-4,
    val_split: float = 0.05,
    patience: int = 5,
    speaker_balance_power: float = 0.5,
    run_name: str = "ja_multispeaker_diffdit_qknorm_bert",
    reset_scheduler: bool = False,
    resume_from: str = "latest.pt",
):
    for p in ("/root/ttsai/src", "/root/ttsai/scripts"):
        if p not in sys.path:
            sys.path.insert(0, p)

    # 1. Run full pytest suite (including multi-speaker + QK-Norm + DiffAttn + ModernBERT)
    res = subprocess.run(
        ["pytest", "-q", "/root/ttsai/tests/test_pipeline.py"],
        env={**dict(__import__("os").environ), "PYTHONPATH": "/root/ttsai/src"},
        capture_output=True,
        text=True,
    )
    print(res.stdout, flush=True)
    if res.returncode != 0:
        print(res.stderr, flush=True)
        raise RuntimeError("pytest failed before multi-speaker training")

    import torch
    from matcha_dit.audio import MelSpectrogramExtractor, load_audio
    from matcha_dit.bert import ModernBERTFeatureExtractor
    from matcha_dit.config import AudioConfig
    from matcha_dit.dataset import _load_jsut_items
    from matcha_dit.text import create_tokenizer
    import infer
    import train

    ms_root = Path("/vol/data/multispeaker")
    ms_root.mkdir(parents=True, exist_ok=True)
    manifest_path = ms_root / "manifest.txt"
    mel_cache_dir = ms_root / "mel_cache"
    bert_cache_dir = ms_root / "bert_cache"
    stats_path = ms_root / "mel_stats.json"

    # 2. Gather all 4 corpora into unified manifest
    if not manifest_path.exists():
        rows: list[tuple[str, str, str, str]] = []

        # (a) JSUT v1.1 (already in /vol/data/jsut_ver1.1)
        jsut_dir = Path("/vol/data/jsut_ver1.1")
        if jsut_dir.exists():
            jsut_items = _load_jsut_items(jsut_dir)
            for utt_id, text, wav_path in jsut_items:
                rows.append((f"jsut_{utt_id}", "jsut", str(wav_path), _clean_ja_text(text)))
            print(f"[JSUT] Added {len(jsut_items)} utterances", flush=True)
        else:
            raise RuntimeError("JSUT not found at /vol/data/jsut_ver1.1")

        # (b) JVNV (4 emotional speakers: F1, F2, M1, M2)
        rows.extend(_prepare_jvnv(ms_root))

        # (c) Tsukuyomi-chan corpus Vol.1
        rows.extend(_prepare_tsukuyomi(ms_root))

        # (d) Amitaro ITA corpus (5 styles)
        rows.extend(_prepare_amitaro(ms_root))

        with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
            for utt_id, spk, wav_p, text in rows:
                f.write(f"{utt_id}|{spk}|{wav_p}|{text}\n")
        vol.commit()
        print(f"Wrote unified manifest with {len(rows)} utterances to {manifest_path}", flush=True)
    else:
        rows = [
            tuple(line.strip().split("|", maxsplit=3))
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"Reusing existing manifest ({len(rows)} utterances)", flush=True)

    # Print speaker breakdown
    from collections import Counter
    spk_counts = Counter(r[1] for r in rows)
    print(f"Speaker counts ({len(spk_counts)} speakers): {dict(sorted(spk_counts.items()))}", flush=True)

    # 3. Precompute Mel cache & exact multi-speaker (mean, std)
    audio_cfg = AudioConfig()
    mel_cache_dir.mkdir(parents=True, exist_ok=True)
    if not stats_path.exists() or sum(1 for _ in mel_cache_dir.glob("*.pt")) < int(len(rows) * 0.98):
        print(f"Precomputing multi-speaker mel cache for {len(rows)} utterances on GPU...", flush=True)
        extractor = MelSpectrogramExtractor(audio_cfg).to("cuda").eval()
        raw_mels: list[tuple[str, torch.Tensor]] = []
        total_sum = 0.0
        total_sq = 0.0
        total_cnt = 0
        with torch.no_grad():
            for idx, (utt_id, _spk, wav_p, _text) in enumerate(rows, 1):
                wav = load_audio(wav_p, target_sr=audio_cfg.sample_rate).to("cuda")
                mel = extractor(wav)
                if mel.dim() == 3:
                    mel = mel.squeeze(0)
                mel_cpu = mel.detach().to(torch.float32).cpu()
                raw_mels.append((utt_id, mel_cpu.to(torch.float16)))
                v = mel_cpu.to(torch.float64)
                total_sum += float(v.sum().item())
                total_sq += float((v * v).sum().item())
                total_cnt += v.numel()
                if idx % 2000 == 0 or idx == len(rows):
                    print(f"[mel] {idx}/{len(rows)}", flush=True)
        mel_mean = total_sum / max(total_cnt, 1)
        mel_std = max(math.sqrt(max(total_sq / max(total_cnt, 1) - mel_mean * mel_mean, 0.0)), 1e-5)
        for utt_id, m16 in raw_mels:
            normed = (m16.to(torch.float32) - mel_mean) / mel_std
            torch.save(normed.to(torch.float16), mel_cache_dir / f"{utt_id}.pt")
        stats_path.write_text(json.dumps({"mean": mel_mean, "std": mel_std}, indent=2), encoding="utf-8")
        vol.commit()
        print(f"Saved multi-speaker mel cache | mean={mel_mean:.4f}, std={mel_std:.4f}", flush=True)
    else:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        mel_mean, mel_std = float(stats["mean"]), float(stats["std"])
        print(f"Reusing multi-speaker mel cache | mean={mel_mean:.4f}, std={mel_std:.4f}", flush=True)

    # 4. Precompute ModernBERT cache for all multi-speaker utterances
    bert_cache_dir.mkdir(parents=True, exist_ok=True)
    if sum(1 for _ in bert_cache_dir.glob("*.pt")) < int(len(rows) * 0.98):
        print(f"Precomputing ModernBERT cache for {len(rows)} utterances on GPU...", flush=True)
        tokenizer = create_tokenizer("ja")
        bert_ext = ModernBERTFeatureExtractor("sbintuitions/modernbert-ja-130m", device="cuda", dtype=torch.float16)
        for idx, (utt_id, _spk, _wav_p, text) in enumerate(rows, 1):
            out_p = bert_cache_dir / f"{utt_id}.pt"
            if not out_p.exists():
                t_len = len(tokenizer.encode(text, add_blank=True))
                feat = bert_ext.extract(text, target_len=t_len)
                torch.save(feat.to(torch.float16), out_p)
            if idx % 2000 == 0 or idx == len(rows):
                print(f"[bert] {idx}/{len(rows)}", flush=True)
        vol.commit()
    else:
        print("Reusing existing multi-speaker ModernBERT cache", flush=True)

    # 5. Train multi-speaker Matcha-DiffDiT-QK-Norm-ModernBERT-Vocos
    output_dir = Path("/vol/outputs") / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_path = output_dir / "checkpoints" / resume_from
    train_args = [
        "--dataset", "manifest",
        "--manifest-path", str(manifest_path),
        "--lang", "ja",
        "--cache-dir", str(mel_cache_dir),
        "--bert-cache-dir", str(bert_cache_dir),
        "--output-dir", str(output_dir),
        "--mel-mean", str(mel_mean),
        "--mel-std", str(mel_std),
        "--speaker-balance-power", str(speaker_balance_power),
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

    train.main(train_args)
    vol.commit()

    # 6. Synthesize sample audio for each speaker from best.pt
    best_path = output_dir / "checkpoints" / "best.pt"
    ckpt_path = best_path if best_path.exists() else (output_dir / "checkpoints" / "latest.pt")
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    for spk in sorted(spk_counts.keys()):
        out_wav = samples_dir / f"speaker_{spk}.wav"
        infer.main([
            "--checkpoint", str(ckpt_path),
            "--speaker-name", spk,
            "--text", "こんにちは！今日はとても良い天気なので、一緒に楽しくお話ししましょうね。",
            "--output", str(out_wav),
            "--n-timesteps", "20",
            "--cfg-scale", "1.5",
            "--temperature", "0.667",
            "--solver", "midpoint",
        ])
    vol.commit()
    return {"run_name": run_name, "speakers": dict(sorted(spk_counts.items())), "checkpoint": str(ckpt_path)}


@app.local_entrypoint()
def main(
    max_steps: int = 30000,
    batch_size: int = 32,
    lr: float = 4e-4,
    val_split: float = 0.05,
    patience: int = 5,
    speaker_balance_power: float = 0.5,
    run_name: str = "ja_multispeaker_diffdit_qknorm_bert",
    reset_scheduler: bool = False,
    resume_from: str = "latest.pt",
):
    res = train_multispeaker_ja.remote(
        max_steps=max_steps,
        batch_size=batch_size,
        lr=lr,
        val_split=val_split,
        patience=patience,
        speaker_balance_power=speaker_balance_power,
        run_name=run_name,
        reset_scheduler=reset_scheduler,
        resume_from=resume_from,
    )
    print(res)
    return res
