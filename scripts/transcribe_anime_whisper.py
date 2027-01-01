#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import torch
from transformers import pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe sliced wav files with litagin/anime-whisper"
    )
    parser.add_argument(
        "--wav-dir", type=str, required=True,
        help="Directory containing sliced *.wav files",
    )
    parser.add_argument(
        "--output-transcript", type=str, required=True,
        help="Output path for JSUT-format transcript_utf8.txt",
    )
    parser.add_argument("--model-id", type=str, default="litagin/anime-whisper")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--min-chars", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=120)
    return parser


def _has_hallucination_loop(text: str) -> bool:
    # Consecutive repetition of a 3+ character substring at least 6 times.
    if re.search(r"(.{3,}?)\1{5,}", text, flags=re.DOTALL):
        return True
    # Same 3+ character substring appearing at least 6 times anywhere.
    max_unit = len(text) // 6
    for unit_len in range(3, max_unit + 1):
        counts = Counter(
            text[i : i + unit_len]
            for i in range(0, len(text) - unit_len + 1)
        )
        if any(count >= 6 for count in counts.values()):
            return True
    return False


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    wav_dir = Path(args.wav_dir)
    wav_files = sorted(wav_dir.glob("*.wav"), key=lambda p: p.name)

    device = str(args.device)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model_id,
        torch_dtype=dtype,
        device=device,
        batch_size=int(args.batch_size),
    )
    generate_kwargs = {
        "language": "Japanese",
        "no_repeat_ngram_size": 0,
        "repetition_penalty": 1.0,
    }

    kept: list[tuple[str, str]] = []
    transcribed = 0
    batch_size = max(1, int(args.batch_size))

    for offset in range(0, len(wav_files), batch_size):
        batch_paths = wav_files[offset : offset + batch_size]
        outputs = asr(
            [str(p) for p in batch_paths],
            generate_kwargs=generate_kwargs,
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        for wav_path, result in zip(batch_paths, outputs):
            transcribed += 1
            if isinstance(result, dict):
                raw_text = result.get("text", "")
            else:
                raw_text = str(result)
            text = re.sub(r"\s+", " ", str(raw_text)).strip()
            if not text:
                continue
            if len(text) < int(args.min_chars) or len(text) > int(args.max_chars):
                continue
            if _has_hallucination_loop(text):
                continue
            kept.append((wav_path.stem, text))
        if transcribed % (batch_size * 10) == 0 or transcribed == len(wav_files):
            print(
                f"Progress: {transcribed}/{len(wav_files)} transcribed, {len(kept)} kept",
                flush=True,
            )

    output_path = Path(args.output_transcript)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        for utt_id, text in kept:
            f.write(f"{utt_id}:{text}\n")

    print(
        f"Transcribed: {transcribed} / {len(wav_files)} | kept: {len(kept)}",
        flush=True,
    )
    print("Sample lines:", flush=True)
    for utt_id, text in kept[:5]:
        print(f"{utt_id}:{text}", flush=True)


if __name__ == "__main__":
    main()
