from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .audio import MelSpectrogramExtractor, load_audio
from .config import AudioConfig
from .text import EnglishTokenizer, JapaneseTokenizer


def _load_ljspeech_items(
    data_dir: Path,
    max_samples: int | None = None,
) -> list[tuple[str, str]]:
    metadata_path = data_dir / "metadata.csv"
    wavs_dir = data_dir / "wavs"

    items: list[tuple[str, str]] = []
    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE)
        for row in reader:
            if not row:
                continue
            utt_id = row[0].strip()
            if not utt_id:
                continue
            raw_text = row[1].strip() if len(row) > 1 else ""
            norm_text = row[2].strip() if len(row) > 2 else ""
            text = norm_text or raw_text
            if len(text) > 200:
                continue
            if not (wavs_dir / f"{utt_id}.wav").exists():
                continue
            items.append((utt_id, text))

    if max_samples is not None:
        items = items[:max_samples]
    return items


def _load_jsut_items(
    data_dir: Path,
    subsets: tuple[str, ...] | None = None,
    max_samples: int | None = None,
) -> list[tuple[str, str, Path]]:
    data_path = Path(data_dir)

    if (data_path / "transcript_utf8.txt").exists() and (data_path / "wav").is_dir():
        subset_dirs = [data_path]
    elif subsets is None:
        subset_dirs = [
            path
            for path in sorted(data_path.iterdir())
            if path.is_dir()
            and (path / "transcript_utf8.txt").exists()
            and (path / "wav").is_dir()
        ]
    else:
        subset_dirs = [data_path / subset for subset in subsets]

    items: list[tuple[str, str, Path]] = []
    for subset_dir in subset_dirs:
        transcript_path = subset_dir / "transcript_utf8.txt"
        if not transcript_path.exists():
            continue
        wavs_dir = subset_dir / "wav"
        with transcript_path.open("r", encoding="utf-8-sig", newline="") as f:
            for line in f:
                line = line.strip()
                if not line or ":" not in line:
                    continue
                utt_id, text = line.split(":", 1)
                utt_id = utt_id.strip()
                text = text.strip()
                if not utt_id:
                    continue
                wav_path = wavs_dir / f"{utt_id}.wav"
                if not wav_path.exists():
                    continue
                items.append((utt_id, text, wav_path))

    if max_samples is not None:
        items = items[:max_samples]
    return items


def precompute_ljspeech_mels(
    data_dir: str | Path,
    cache_dir: str | Path,
    audio_cfg: AudioConfig,
    device: str | torch.device = "cpu",
    max_samples: int | None = None,
) -> tuple[float, float]:
    """Precompute normalized float16 mel caches and return dataset (mean, std)."""
    data_path = Path(data_dir)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    items = _load_ljspeech_items(data_path, max_samples=max_samples)

    dev = torch.device(device)
    if dev.type == "cpu" and torch.cuda.is_available():
        dev = torch.device("cuda")
    extractor = MelSpectrogramExtractor(audio_cfg).to(dev).eval()

    raw_mels: list[torch.Tensor] = []
    total_sum = 0.0
    total_sq_sum = 0.0
    total_count = 0
    with torch.no_grad():
        for utt_id, _ in items:
            wav_path = data_path / "wavs" / f"{utt_id}.wav"
            waveform = load_audio(wav_path, target_sr=audio_cfg.sample_rate)
            waveform = waveform.to(dev)
            mel = extractor(waveform)
            if mel.dim() == 3:
                mel = mel.squeeze(0)
            mel = mel.detach().to(torch.float32).cpu()
            raw_mels.append(mel.to(torch.float16))
            values = mel.to(torch.float64)
            total_sum += float(values.sum().item())
            total_sq_sum += float((values * values).sum().item())
            total_count += values.numel()

    if total_count == 0:
        mean = float(audio_cfg.mel_mean)
        std = float(audio_cfg.mel_std)
    else:
        mean = total_sum / total_count
        variance = max(total_sq_sum / total_count - mean * mean, 0.0)
        std = math.sqrt(variance)
        if std < 1e-5:
            std = 1e-5

    for (utt_id, _), mel_f16 in zip(items, raw_mels):
        normalized = (mel_f16.to(torch.float32) - mean) / std
        torch.save(
            normalized.to(torch.float16),
            cache_path / f"{utt_id}.pt",
        )

    return float(mean), float(std)


def precompute_jsut_mels(
    data_dir: str | Path,
    cache_dir: str | Path,
    audio_cfg: AudioConfig,
    device: str | torch.device = "cpu",
    subsets: tuple[str, ...] | None = None,
    max_samples: int | None = None,
    use_cfg_stats: bool = False,
) -> tuple[float, float]:
    """Precompute normalized float16 JSUT mel caches and return (mean, std)."""
    data_path = Path(data_dir)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    items = _load_jsut_items(
        data_path, subsets=subsets, max_samples=max_samples
    )

    dev = torch.device(device)
    if dev.type == "cpu" and torch.cuda.is_available():
        dev = torch.device("cuda")
    extractor = MelSpectrogramExtractor(audio_cfg).to(dev).eval()

    raw_mels: list[torch.Tensor] = []
    total_sum = 0.0
    total_sq_sum = 0.0
    total_count = 0
    with torch.no_grad():
        for _, _, wav_path in items:
            waveform = load_audio(wav_path, target_sr=audio_cfg.sample_rate)
            waveform = waveform.to(dev)
            mel = extractor(waveform)
            if mel.dim() == 3:
                mel = mel.squeeze(0)
            mel = mel.detach().to(torch.float32).cpu()
            raw_mels.append(mel.to(torch.float16))
            values = mel.to(torch.float64)
            total_sum += float(values.sum().item())
            total_sq_sum += float((values * values).sum().item())
            total_count += values.numel()

    if use_cfg_stats:
        mean = float(audio_cfg.mel_mean)
        std = float(audio_cfg.mel_std)
    elif total_count == 0:
        mean = float(audio_cfg.mel_mean)
        std = float(audio_cfg.mel_std)
    else:
        mean = total_sum / total_count
        variance = max(total_sq_sum / total_count - mean * mean, 0.0)
        std = math.sqrt(variance)
        if std < 1e-5:
            std = 1e-5

    for (utt_id, _, _), mel_f16 in zip(items, raw_mels):
        normalized = (mel_f16.to(torch.float32) - mean) / std
        torch.save(
            normalized.to(torch.float16),
            cache_path / f"{utt_id}.pt",
        )

    return float(mean), float(std)


class LJSpeechDataset(Dataset):
    """LJSpeech dataset reading metadata.csv and wavs/{id}.wav."""

    def __init__(
        self,
        data_dir: str | Path,
        audio_cfg: AudioConfig,
        tokenizer: EnglishTokenizer,
        max_mel_len: int = 1000,
        max_samples: int | None = None,
        add_blank: bool = True,
        cache_mels: bool = False,
        cache_dir: str | Path | None = None,
        bert_cache_dir: str | Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.audio_cfg = audio_cfg
        self.tokenizer = tokenizer
        self.max_mel_len = max_mel_len
        self.add_blank = add_blank
        self.cache_mels = cache_mels
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bert_cache_dir = (
            Path(bert_cache_dir) if bert_cache_dir is not None else None
        )

        self.extractor = MelSpectrogramExtractor(audio_cfg)

        items = _load_ljspeech_items(self.data_dir, max_samples=max_samples)
        self.items = items
        # Pre-encode text once to avoid repeated G2P overhead in DataLoader workers.
        self.encoded_texts: list[list[int]] = [
            self.tokenizer.encode(text, add_blank=self.add_blank)
            for _, text in self.items
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        utt_id, text = self.items[idx]
        mel: torch.Tensor | None = None

        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{utt_id}.pt"
            if cache_path.exists():
                mel = torch.load(cache_path, map_location="cpu", weights_only=True)
                if mel.dim() == 3:
                    mel = mel.squeeze(0)
                mel = mel.to(torch.float32)
            else:
                wav_path = self.data_dir / "wavs" / f"{utt_id}.wav"
                waveform = load_audio(
                    wav_path, target_sr=self.audio_cfg.sample_rate
                )
                with torch.no_grad():
                    mel = self.extractor(waveform)
                    mel = self.extractor.normalize(mel)
                if mel.dim() == 3:
                    mel = mel.squeeze(0)
                mel = mel.to(torch.float32)
                torch.save(
                    mel.to(torch.float16).cpu(),
                    cache_path,
                )

        if mel is None:
            wav_path = self.data_dir / "wavs" / f"{utt_id}.wav"
            waveform = load_audio(wav_path, target_sr=self.audio_cfg.sample_rate)
            with torch.no_grad():
                mel = self.extractor(waveform)
                mel = self.extractor.normalize(mel)
            if mel.dim() == 3:
                mel = mel.squeeze(0)
            mel = mel.to(torch.float32)

        if mel.shape[-1] > self.max_mel_len:
            mel = mel[:, : self.max_mel_len]

        text_ids = torch.tensor(self.encoded_texts[idx], dtype=torch.long)
        item: dict[str, Any] = {
            "text_ids": text_ids,
            "mel": mel,
            "text": text,
        }
        if self.bert_cache_dir is not None:
            bert_path = self.bert_cache_dir / f"{utt_id}.pt"
            if bert_path.exists():
                bert_feat = torch.load(
                    bert_path, map_location="cpu", weights_only=True
                )
                item["bert_feat"] = bert_feat.to(torch.float32)
        return item


class JSUTDataset(Dataset):
    """JSUT dataset reading transcript_utf8.txt and wav/{id}.wav files."""

    def __init__(
        self,
        data_dir: str | Path,
        audio_cfg: AudioConfig,
        tokenizer: JapaneseTokenizer,
        max_mel_len: int = 1000,
        max_samples: int | None = None,
        add_blank: bool = True,
        cache_dir: str | Path | None = None,
        subsets: tuple[str, ...] | None = None,
        bert_cache_dir: str | Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.audio_cfg = audio_cfg
        self.tokenizer = tokenizer
        self.max_mel_len = max_mel_len
        self.add_blank = add_blank
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.subsets = subsets
        self.bert_cache_dir = (
            Path(bert_cache_dir) if bert_cache_dir is not None else None
        )

        self.extractor = MelSpectrogramExtractor(audio_cfg)

        items = _load_jsut_items(
            self.data_dir, subsets=subsets, max_samples=max_samples
        )
        self.items = items
        # Pre-encode text once to avoid repeated G2P overhead in DataLoader workers.
        self.encoded_texts: list[list[int]] = [
            self.tokenizer.encode(text, add_blank=self.add_blank)
            for _, text, _ in self.items
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        utt_id, text, wav_path = self.items[idx]
        mel: torch.Tensor | None = None

        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{utt_id}.pt"
            if cache_path.exists():
                mel = torch.load(cache_path, map_location="cpu", weights_only=True)
                if mel.dim() == 3:
                    mel = mel.squeeze(0)
                mel = mel.to(torch.float32)
            else:
                waveform = load_audio(
                    wav_path, target_sr=self.audio_cfg.sample_rate
                )
                with torch.no_grad():
                    mel = self.extractor(waveform)
                    mel = self.extractor.normalize(mel)
                if mel.dim() == 3:
                    mel = mel.squeeze(0)
                mel = mel.to(torch.float32)
                torch.save(
                    mel.to(torch.float16).cpu(),
                    cache_path,
                )

        if mel is None:
            waveform = load_audio(wav_path, target_sr=self.audio_cfg.sample_rate)
            with torch.no_grad():
                mel = self.extractor(waveform)
                mel = self.extractor.normalize(mel)
            if mel.dim() == 3:
                mel = mel.squeeze(0)
            mel = mel.to(torch.float32)

        if mel.shape[-1] > self.max_mel_len:
            mel = mel[:, : self.max_mel_len]

        text_ids = torch.tensor(self.encoded_texts[idx], dtype=torch.long)
        item: dict[str, Any] = {
            "text_ids": text_ids,
            "mel": mel,
            "text": text,
        }
        if self.bert_cache_dir is not None:
            bert_path = self.bert_cache_dir / f"{utt_id}.pt"
            if bert_path.exists():
                bert_feat = torch.load(
                    bert_path, map_location="cpu", weights_only=True
                )
                item["bert_feat"] = bert_feat.to(torch.float32)
        return item


class MultiSpeakerManifestDataset(Dataset):
    """Multi-speaker dataset reading a unified manifest.

    Each manifest line has the format::

        utt_id|speaker_name|wav_path|text
    """

    def __init__(
        self,
        manifest_path: str | Path,
        audio_cfg: AudioConfig,
        tokenizer: EnglishTokenizer | JapaneseTokenizer,
        max_mel_len: int = 1000,
        max_samples: int | None = None,
        add_blank: bool = True,
        cache_dir: str | Path | None = None,
        bert_cache_dir: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.audio_cfg = audio_cfg
        self.tokenizer = tokenizer
        self.max_mel_len = max_mel_len
        self.add_blank = add_blank
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bert_cache_dir = (
            Path(bert_cache_dir) if bert_cache_dir is not None else None
        )

        self.extractor = MelSpectrogramExtractor(audio_cfg)

        items: list[tuple[str, str, Path, str]] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if max_samples is not None and len(items) >= max_samples:
                    break
                parts = line.split("|", maxsplit=3)
                if len(parts) < 4:
                    continue
                utt_id, speaker_name, wav_path_str, text = (
                    part.strip() for part in parts
                )
                if not utt_id or not speaker_name:
                    continue
                wav_path = Path(wav_path_str)
                if not wav_path.is_absolute():
                    candidate = self.manifest_path.parent / wav_path
                    if candidate.exists():
                        wav_path = candidate
                items.append((utt_id, speaker_name, wav_path, text))

        self.items = items
        self.speaker_names: list[str] = sorted(
            {speaker_name for _, speaker_name, _, _ in items}
        )
        self.speaker_to_id: dict[str, int] = {
            name: idx for idx, name in enumerate(self.speaker_names)
        }
        self.speaker_ids: list[int] = [
            self.speaker_to_id[speaker_name]
            for _, speaker_name, _, _ in items
        ]
        # Pre-encode text once to avoid repeated G2P overhead in DataLoader workers.
        self.encoded_texts: list[list[int]] = [
            self.tokenizer.encode(text, add_blank=self.add_blank)
            for _, _, _, text in self.items
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        utt_id, _, wav_path, text = self.items[idx]
        mel: torch.Tensor | None = None

        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{utt_id}.pt"
            if cache_path.exists():
                mel = torch.load(cache_path, map_location="cpu", weights_only=True)
                if mel.dim() == 3:
                    mel = mel.squeeze(0)
                mel = mel.to(torch.float32)
            else:
                waveform = load_audio(
                    wav_path, target_sr=self.audio_cfg.sample_rate
                )
                with torch.no_grad():
                    mel = self.extractor(waveform)
                    mel = self.extractor.normalize(mel)
                if mel.dim() == 3:
                    mel = mel.squeeze(0)
                mel = mel.to(torch.float32)
                torch.save(mel.to(torch.float16).cpu(), cache_path)

        if mel is None:
            waveform = load_audio(wav_path, target_sr=self.audio_cfg.sample_rate)
            with torch.no_grad():
                mel = self.extractor(waveform)
                mel = self.extractor.normalize(mel)
            if mel.dim() == 3:
                mel = mel.squeeze(0)
            mel = mel.to(torch.float32)

        if mel.shape[-1] > self.max_mel_len:
            mel = mel[:, : self.max_mel_len]

        text_ids = torch.tensor(self.encoded_texts[idx], dtype=torch.long)
        item: dict[str, Any] = {
            "text_ids": text_ids,
            "mel": mel,
            "text": text,
            "speaker_id": int(self.speaker_ids[idx]),
        }
        if self.bert_cache_dir is not None:
            bert_path = self.bert_cache_dir / f"{utt_id}.pt"
            if bert_path.exists():
                bert_feat = torch.load(
                    bert_path, map_location="cpu", weights_only=True
                )
                item["bert_feat"] = bert_feat.to(torch.float32)
        return item


def build_speaker_balanced_sampler(
    speaker_ids: list[int], power: float = 0.5
) -> WeightedRandomSampler:
    """Build a sampler giving each speaker probability proportional to N_s**power."""
    if not speaker_ids:
        raise ValueError("speaker_ids must not be empty")
    counts: dict[int, int] = {}
    for speaker_id in speaker_ids:
        counts[speaker_id] = counts.get(speaker_id, 0) + 1
    weights = [
        float(counts[int(speaker_id)]) ** (power - 1.0)
        for speaker_id in speaker_ids
    ]
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(speaker_ids),
        replacement=True,
    )


class SyntheticTTSDataset(Dataset):
    """Deterministic synthetic dataset for CPU smoke tests and unit tests."""

    def __init__(
        self,
        num_samples: int = 64,
        vocab_size: int = 128,
        n_mels: int = 100,
        seed: int = 42,
        min_text_len: int = 12,
        max_text_len: int = 30,
        min_mel_len: int = 40,
        max_mel_len: int = 120,
    ) -> None:
        self.num_samples = num_samples
        self.vocab_size = vocab_size
        self.n_mels = n_mels
        self.seed = seed
        self.min_text_len = min_text_len
        self.max_text_len = max_text_len
        self.min_mel_len = min_mel_len
        self.max_mel_len = max_mel_len

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        gen = torch.Generator()
        gen.manual_seed(self.seed + idx)

        text_len = int(
            torch.randint(self.min_text_len, self.max_text_len + 1, (1,), generator=gen)
        )
        # Avoid special ids 0..4 for text tokens.
        low = min(5, self.vocab_size - 1)
        text_ids = torch.randint(
            low, self.vocab_size, (text_len,), dtype=torch.long, generator=gen
        )

        mel_len = int(
            torch.randint(self.min_mel_len, self.max_mel_len + 1, (1,), generator=gen)
        )
        mel_len = max(mel_len, text_len + 1)

        # Smooth deterministic synthetic mel: sums of low-frequency sinusoids.
        t = torch.linspace(0.0, 1.0, mel_len)
        base = torch.zeros(self.n_mels, mel_len)
        freqs = torch.rand(self.n_mels, 1, generator=gen) * 4.0 + 1.0
        phases = torch.rand(self.n_mels, 1, generator=gen) * 2.0 * math.pi
        amps = torch.rand(self.n_mels, 1, generator=gen)
        base = amps * torch.sin(2.0 * math.pi * freqs * t.unsqueeze(0) + phases)
        # Add slow frequency-dependent trend for spectral smoothness.
        trend = torch.linspace(-0.5, 0.5, self.n_mels).unsqueeze(1)
        mel = (base + trend).to(torch.float32)

        return {
            "text_ids": text_ids,
            "mel": mel,
            "text": f"synthetic sample {idx}",
        }


def tts_collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    if not batch:
        raise ValueError("tts_collate_fn received an empty batch")

    batch_size = len(batch)
    text_lengths = torch.tensor(
        [int(item["text_ids"].shape[0]) for item in batch], dtype=torch.long
    )
    mel_lengths = torch.tensor(
        [int(item["mel"].shape[-1]) for item in batch], dtype=torch.long
    )

    max_text_len = int(text_lengths.max().item())
    text_ids = torch.zeros(batch_size, max_text_len, dtype=torch.long)
    for i, item in enumerate(batch):
        ids = item["text_ids"]
        text_ids[i, : ids.shape[0]] = ids.to(torch.long)

    n_mels = int(batch[0]["mel"].shape[0])
    max_mel_len = int(mel_lengths.max().item())
    mel = torch.zeros(batch_size, n_mels, max_mel_len, dtype=torch.float32)
    for i, item in enumerate(batch):
        m = item["mel"]
        mel[i, :, : m.shape[-1]] = m.to(torch.float32)

    batch_dict: dict[str, torch.Tensor] = {
        "text_ids": text_ids,
        "text_lengths": text_lengths,
        "mel": mel,
        "mel_lengths": mel_lengths,
    }

    if any("bert_feat" in item for item in batch):
        first_feat = next(
            item["bert_feat"] for item in batch if "bert_feat" in item
        )
        bert_dim = int(first_feat.shape[0])
        bert_feat = torch.zeros(
            batch_size, bert_dim, max_text_len, dtype=torch.float32
        )
        for i, item in enumerate(batch):
            feat = item.get("bert_feat")
            if feat is None:
                continue
            feat = feat.to(torch.float32)
            length = min(feat.shape[-1], max_text_len)
            bert_feat[i, : feat.shape[0], :length] = feat[:bert_dim, :length]
        batch_dict["bert_feat"] = bert_feat

    if any("speaker_id" in item for item in batch):
        batch_dict["speaker_ids"] = torch.tensor(
            [int(item.get("speaker_id", 0)) for item in batch],
            dtype=torch.long,
        )

    return batch_dict
