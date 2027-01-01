#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Slice long audio files into speech segments with Silero VAD"
    )
    parser.add_argument(
        "--input-dir", type=str, required=True,
        help="Directory containing wav/flac audio files",
    )
    parser.add_argument(
        "--output-dir", type=str, required=True,
        help="Output directory; sliced wavs are written into output_dir/wav/",
    )
    parser.add_argument("--min-sec", type=float, default=2.0)
    parser.add_argument("--max-sec", type=float, default=10.0)
    parser.add_argument("--min-silence-dur-ms", type=int, default=700)
    parser.add_argument("--margin-ms", type=int, default=200)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Silero VAD speech probability threshold",
    )
    return parser


def _load_vad():
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad

        return load_silero_vad(), get_speech_timestamps
    except ImportError:
        model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad")
        return model, utils[0]


def _resample(waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return waveform
    return torchaudio.functional.resample(waveform, orig_sr, target_sr)


def _load_audio(path: Path) -> tuple[torch.Tensor, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    data = data.reshape(-1)
    return torch.from_numpy(np.ascontiguousarray(data)), int(sr)


def _split_long_segment(
    start: float, end: float, max_sec: float
) -> list[tuple[float, float]]:
    pieces: list[tuple[float, float]] = []
    cur = start
    while end - cur > max_sec + 1e-9:
        pieces.append((cur, cur + max_sec))
        cur += max_sec
    if end - cur > 1e-9:
        pieces.append((cur, end))
    return pieces


def slice_file(
    path: Path,
    output_wav_dir: Path,
    model,
    get_speech_timestamps,
    args: argparse.Namespace,
) -> tuple[int, float]:
    waveform, sr = _load_audio(path)
    if waveform.numel() == 0:
        return 0, 0.0

    target_sr = int(args.sample_rate)
    wav_target = _resample(waveform, sr, target_sr)
    wav_vad = _resample(waveform, sr, 16000)
    total_sec = float(wav_target.numel()) / float(target_sr)

    timestamps = get_speech_timestamps(
        wav_vad,
        model,
        sampling_rate=16000,
        min_silence_duration_ms=int(args.min_silence_dur_ms),
        threshold=float(args.threshold),
        return_seconds=True,
    )

    raw_segments: list[tuple[float, float]] = []
    for item in timestamps:
        start = max(0.0, float(item["start"]))
        end = min(total_sec, float(item["end"]))
        if end > start:
            raw_segments.append((start, end))

    min_sec = float(args.min_sec)
    max_sec = float(args.max_sec)
    max_gap = max(float(args.min_silence_dur_ms) / 1000.0, 0.8)

    merged: list[list[float]] = []
    for start, end in raw_segments:
        if not merged:
            merged.append([start, end])
            continue
        prev_start, prev_end = merged[-1]
        gap = start - prev_end
        combined = end - prev_start
        if gap <= max_gap and combined <= max_sec:
            merged[-1][1] = max(prev_end, end)
        else:
            merged.append([start, end])

    split_segments: list[tuple[float, float]] = []
    for start, end in merged:
        if end - start > max_sec:
            split_segments.extend(_split_long_segment(start, end, max_sec))
        else:
            split_segments.append((start, end))

    pad_sec = float(args.margin_ms) / 1000.0
    saved = 0
    saved_duration = 0.0
    stem = path.stem

    for start, end in split_segments:
        padded_start = max(0.0, start - pad_sec)
        padded_end = min(total_sec, end + pad_sec)
        start_idx = max(0, int(round(padded_start * target_sr)))
        end_idx = min(wav_target.numel(), int(round(padded_end * target_sr)))
        if end_idx <= start_idx:
            continue
        segment = wav_target[start_idx:end_idx]
        duration = float(segment.numel()) / float(target_sr)
        if duration < min_sec:
            continue
        rms = float(torch.sqrt(torch.mean(segment * segment)).item())
        if rms < 1e-4:
            continue
        peak = float(segment.abs().max().item())
        if peak > 0.99:
            segment = segment * (0.99 / peak)
        segment = torch.clamp(segment, -1.0, 1.0)

        out_path = output_wav_dir / f"{stem}_{saved:04d}.wav"
        sf.write(
            str(out_path),
            segment.detach().cpu().numpy(),
            target_sr,
            subtype="PCM_16",
        )
        saved += 1
        saved_duration += duration

    return saved, saved_duration


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_wav_dir = output_dir / "wav"
    output_wav_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".wav", ".flac"}],
        key=lambda p: p.name,
    )

    model, get_speech_timestamps = _load_vad()

    files_processed = 0
    total_slices = 0
    total_duration = 0.0

    for path in files:
        try:
            saved, duration = slice_file(
                path, output_wav_dir, model, get_speech_timestamps, args
            )
        except Exception as exc:
            print(f"Failed to process {path}: {exc}", flush=True)
            continue
        files_processed += 1
        total_slices += saved
        total_duration += duration
        print(f"{path.name}: {saved} slices", flush=True)

    print(f"Total files processed: {files_processed}", flush=True)
    print(f"Total slices saved: {total_slices}", flush=True)
    print(f"Total audio duration: {total_duration / 60.0:.2f} minutes", flush=True)


if __name__ == "__main__":
    main()
