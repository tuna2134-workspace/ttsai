from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class ModernBERTFeatureExtractor(nn.Module):
    """Extract sentence-level semantic/emotion features using ModernBERT."""

    def __init__(
        self,
        model_id: str,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.model_id = model_id
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(
            model_id, output_hidden_states=True
        )
        self.model.to(device=self.device)
        if dtype is not None:
            self.model.to(dtype=dtype)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @torch.inference_mode()
    def extract(self, text: str, target_len: int) -> torch.Tensor:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        inputs = {
            key: value.to(self.device) for key, value in inputs.items()
        }
        outputs = self.model(**inputs, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            hidden_states = (outputs.last_hidden_state,)
        selected = (
            hidden_states[-3:] if len(hidden_states) >= 3 else hidden_states
        )
        features = torch.stack(selected, dim=0).mean(dim=0)  # [1, L_sub, D]
        features = features.transpose(1, 2).to(dtype=torch.float32)  # [1, D, L]
        if target_len > 1:
            features = F.interpolate(
                features,
                size=target_len,
                mode="linear",
                align_corners=False,
            )
        else:
            features = features.mean(dim=-1, keepdim=True)
        return features.squeeze(0).to(dtype=torch.float32, device="cpu")


def default_bert_model_id(
    language: str, cfg: ModelConfig | None = None
) -> str:
    lang = (language or "en").lower()
    if lang in ("ja", "jp", "japanese"):
        if cfg is not None:
            return cfg.bert_model_ja
        return "sbintuitions/modernbert-ja-130m"
    if cfg is not None:
        return cfg.bert_model_en
    return "answerdotai/ModernBERT-base"


def precompute_bert_features(
    items: list[tuple[str, str]],
    encoded_lengths: list[int],
    cache_dir: str | Path,
    model_id: str,
    device: str | torch.device = "cuda",
) -> None:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    dtype = torch.float16 if dev.type == "cuda" else None
    extractor = ModernBERTFeatureExtractor(model_id, device=dev, dtype=dtype)
    for (utt_id, text), target_len in zip(items, encoded_lengths):
        out_path = cache_path / f"{utt_id}.pt"
        if out_path.exists():
            continue
        feat = extractor.extract(text, int(target_len))
        torch.save(feat.to(torch.float16), out_path)
