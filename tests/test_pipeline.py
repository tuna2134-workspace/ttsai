from __future__ import annotations

import torch

from matcha_dit.audio import MelSpectrogramExtractor
from matcha_dit.config import AudioConfig, ModelConfig
from matcha_dit.dataset import (
    SyntheticTTSDataset,
    build_speaker_balanced_sampler,
    tts_collate_fn,
)
from matcha_dit.diff_attn import DifferentialAttention1D
from matcha_dit.dit import DiTVelocityEstimator
from matcha_dit.mas import monotonic_align
from matcha_dit.model import MatchaDiT
from matcha_dit.text import (
    JA_SYMBOLS,
    EnglishTokenizer,
    JapaneseTokenizer,
    create_tokenizer,
    pp_symbols,
)


def _tiny_model_config(vocab_size: int = 64, n_mels: int = 32) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        n_mels=n_mels,
        encoder_dim=32,
        encoder_layers=2,
        encoder_heads=4,
        encoder_ffn_dim=64,
        encoder_dropout=0.0,
        duration_predictor_channels=32,
        duration_predictor_dropout=0.0,
        dit_dim=32,
        dit_layers=2,
        dit_heads=4,
        dit_mlp_ratio=2.0,
        dit_dropout=0.0,
        cfg_drop_prob=0.0,
    )


def _assert_blank_separated(ids: list[int], tokenizer: EnglishTokenizer) -> None:
    assert ids, "encoded sequence must not be empty"
    assert ids[0] == tokenizer.blank_id
    assert ids[-1] == tokenizer.blank_id
    assert len(ids) % 2 == 1
    assert all(idx == tokenizer.blank_id for idx in ids[0::2])
    assert all(idx != tokenizer.blank_id for idx in ids[1::2])


def test_tokenizer_roundtrip_and_blanks() -> None:
    # Character fallback tokenizer (no phonemizer dependency).
    char_tok = EnglishTokenizer(use_phonemes=False)
    text = "Hello, world!"
    plain = char_tok.encode(text, add_blank=False)
    assert plain
    assert char_tok.decode(plain) == "hello, world!"

    with_blanks = char_tok.encode(text, add_blank=True)
    _assert_blank_separated(with_blanks, char_tok)
    assert with_blanks[1::2] == plain
    assert len(with_blanks) == 2 * len(plain) + 1
    assert char_tok.decode(with_blanks) == "hello, world!"
    assert all(0 <= idx < char_tok.vocab_size for idx in with_blanks)

    # Default tokenizer (phonemes via g2p_en, gracefully falling back to chars).
    tok = EnglishTokenizer()
    ids = tok.encode("Hello world.", add_blank=True)
    _assert_blank_separated(ids, tok)
    no_blank = tok.encode("Hello world.", add_blank=False)
    assert ids[1::2] == no_blank
    assert all(0 <= idx < tok.vocab_size for idx in ids)

    decoded = tok.decode(ids)
    assert decoded.strip() != ""
    if not tok.use_phonemes:
        assert decoded == "hello world."


def test_pp_symbols_and_japanese_tokenizer() -> None:
    def label(
        p3: str,
        *,
        a1: int = -50,
        a2: int = -50,
        a3: int = -50,
        f1: int = -50,
        e3: int = -50,
    ) -> str:
        return (
            f"xx^xx-{p3}+{p3}=xx"
            f"/A:{a1}+{a2}+{a3}"
            f"/B:xx-xx_xx"
            f"/C:xx_xx+xx"
            f"/D:xx+xx_xx"
            f"/E:xx_xx!{e3}_xx"
            f"/F:{f1}_xx"
            f"/G:5_5%0_0"
            f"/H:xx_xx"
            f"/I:xx-xx@xx+xx&xx-xx|xx+xx"
            f"/J:xx_xx"
            f"/K:xx+xx-xx+xx"
        )

    labels = [
        label("sil", e3=2),  # beginning -> ^
        label("I"),  # unvoiced vowel -> i
        label("pau"),  # pause -> _
        label("a", a3=1),  # accent phrase boundary -> #
        label("k", a1=0, a2=1),  # pitch fall -> ]
        label("u", a2=2),
        label("o", a2=1),  # pitch rise -> [
        label("n", a2=2),
        label("sil", e3=2),  # end without question mark -> $
    ]
    symbols = pp_symbols(labels)
    assert symbols == [
        "^",
        "i",
        "_",
        "a",
        "#",
        "k",
        "]",
        "u",
        "o",
        "[",
        "n",
        "$",
    ]
    for sym in ("^", "$", "_", "#", "[", "]"):
        assert sym in symbols
    assert "I" not in symbols  # dropped unvoiced vowel

    kept = pp_symbols(labels, drop_unvoiced_vowels=False)
    assert "I" in kept
    assert "i" not in kept

    question = pp_symbols([label("sil"), label("sil", e3=1)])
    assert question == ["^", "?"]
    assert "?" in question

    ja_tok = create_tokenizer("ja")
    assert isinstance(ja_tok, JapaneseTokenizer)
    assert ja_tok.vocab_size == len(JA_SYMBOLS)
    assert ja_tok.pad_id == 0
    assert ja_tok.blank_id == 4
    assert ja_tok.blank_id < ja_tok.vocab_size
    assert ja_tok.id_to_symbol[ja_tok.blank_id] == "<blank>"
    for sym in ("^", "$", "?", "_", "#", "[", "]"):
        assert sym in ja_tok.symbol_to_id


def test_mel_extractor_shape_and_norm() -> None:
    torch.manual_seed(0)
    cfg = AudioConfig()
    extractor = MelSpectrogramExtractor(cfg)

    waveform = torch.randn(cfg.sample_rate)
    mel = extractor(waveform)
    expected_frames = cfg.sample_rate // cfg.hop_length + 1
    assert mel.shape == (cfg.n_mels, expected_frames)
    assert torch.isfinite(mel).all()

    normed = extractor.normalize(mel)
    assert normed.shape == mel.shape
    assert not torch.allclose(normed, mel)
    recovered = extractor.denormalize(normed)
    assert torch.allclose(recovered, mel, atol=1e-5, rtol=1e-5)

    # Batched input keeps the batch dimension.
    batched = extractor(torch.randn(2, cfg.sample_rate))
    assert batched.shape == (2, cfg.n_mels, expected_frames)


def test_monotonic_align_properties() -> None:
    torch.manual_seed(1)
    b, tx, ty = 2, 5, 9
    scores = torch.randn(b, tx, ty)
    mask = torch.ones(b, tx, ty, dtype=torch.float32)

    path = monotonic_align(scores, mask)
    assert path.shape == scores.shape
    assert torch.equal(path, (path > 0).to(path.dtype))
    assert path.sum(dim=2).min().item() >= 1  # every token gets >= 1 frame

    for idx in range(b):
        p = path[idx]
        # Starts at (0, 0), ends at (tx-1, ty-1).
        assert p[0, 0].item() == 1
        assert p[tx - 1, ty - 1].item() == 1
        # Every mel frame is assigned to exactly one text token.
        assert torch.equal(p.sum(dim=0), torch.ones(ty))
        # Token assignment is monotonic over mel frames.
        owners = p.argmax(dim=0)
        assert torch.equal(owners, torch.sort(owners).values)
        # Each row's assigned frames form a contiguous block.
        for row in range(tx):
            cols = torch.nonzero(p[row], as_tuple=False).flatten()
            assert cols.numel() >= 1
            assert cols[-1] - cols[0] + 1 == cols.numel()

    # Edge case: more text tokens than mel frames. The implementation clamps
    # active text steps to the mel length, so alignment uses the first ty rows.
    tx_big, ty_small = 7, 4
    scores_big = torch.randn(1, tx_big, ty_small)
    mask_big = torch.ones(1, tx_big, ty_small)
    path_big = monotonic_align(scores_big, mask_big)
    assert path_big.shape == scores_big.shape
    p = path_big[0]
    assert p[0, 0].item() == 1
    assert p[ty_small - 1, ty_small - 1].item() == 1
    assert p[ty_small:].sum().item() == 0
    assert torch.equal(p.sum(dim=0), torch.ones(ty_small))
    owners = p[:ty_small].argmax(dim=0)
    assert torch.equal(owners, torch.sort(owners).values)


def test_dit_zero_init_and_masking() -> None:
    torch.manual_seed(2)
    cfg = _tiny_model_config()
    model = DiTVelocityEstimator(cfg).eval()

    b, t_len = 2, 6
    x = torch.randn(b, cfg.n_mels, t_len)
    mu = torch.randn(b, cfg.n_mels, t_len)
    t = torch.rand(b)
    mask = torch.zeros(b, 1, t_len)
    mask[0, :, :4] = 1.0
    mask[1, :, :6] = 1.0

    with torch.no_grad():
        out = model(x, mu, t, mask)
    assert out.shape == (b, cfg.n_mels, t_len)
    # adaLN-Zero + zero-initialized final layer => exact zero velocity at init.
    assert torch.equal(out, torch.zeros_like(out))

    # After breaking the zero init, padding positions must still be masked.
    with torch.no_grad():
        model.final_layer.linear.weight.normal_(mean=0.0, std=0.02)
        out = model(x, mu, t, mask)
    assert torch.isfinite(out).all()
    assert out[0, :, 4:].abs().max().item() == 0.0
    assert out[0, :, :4].abs().sum().item() > 0.0
    assert out[1].abs().sum().item() > 0.0


def test_matcha_dit_loss_and_backward() -> None:
    torch.manual_seed(3)
    cfg = _tiny_model_config(vocab_size=64, n_mels=32)
    dataset = SyntheticTTSDataset(
        num_samples=8,
        vocab_size=cfg.vocab_size,
        n_mels=cfg.n_mels,
        seed=7,
        min_text_len=6,
        max_text_len=12,
        min_mel_len=20,
        max_mel_len=40,
    )
    batch = tts_collate_fn([dataset[0], dataset[1]])

    model = MatchaDiT(cfg)
    model.train()
    losses = model.compute_loss(
        text_ids=batch["text_ids"],
        text_lengths=batch["text_lengths"],
        mel=batch["mel"],
        mel_lengths=batch["mel_lengths"],
    )

    assert "loss" in losses
    for key, value in losses.items():
        if torch.is_tensor(value):
            assert value.ndim == 0, f"{key} should be a scalar"
            assert torch.isfinite(value).all(), f"{key} is not finite"

    if "diff_loss" in losses:
        assert torch.isfinite(losses["diff_loss"]).all()
    if "prior_loss" in losses:
        assert torch.isfinite(losses["prior_loss"]).all()
    if "dur_loss" in losses:
        assert torch.isfinite(losses["dur_loss"]).all()

    losses["loss"].backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "backward must populate at least some gradients"
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_modernbert_conditioning_and_backward() -> None:
    torch.manual_seed(8)
    cfg = _tiny_model_config(vocab_size=64, n_mels=32)
    cfg.use_bert = True
    cfg.bert_dim = 64

    dataset = SyntheticTTSDataset(
        num_samples=4,
        vocab_size=cfg.vocab_size,
        n_mels=cfg.n_mels,
        seed=13,
        min_text_len=6,
        max_text_len=12,
        min_mel_len=20,
        max_mel_len=40,
    )
    batch = tts_collate_fn([dataset[0], dataset[1]])
    b, t_text = batch["text_ids"].shape
    bert_feat = torch.randn(b, cfg.bert_dim, t_text)

    model = MatchaDiT(cfg)
    model.train()
    # Break adaLN/final zero-init so gradients can flow back through style_cond.
    for block in model.decoder.blocks:
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.02)
    torch.nn.init.normal_(
        model.decoder.final_layer.adaLN_modulation[-1].weight, std=0.02
    )
    torch.nn.init.normal_(model.decoder.final_layer.linear.weight, std=0.02)

    losses = model.compute_loss(
        text_ids=batch["text_ids"],
        text_lengths=batch["text_lengths"],
        mel=batch["mel"],
        mel_lengths=batch["mel_lengths"],
        bert_feat=bert_feat,
    )
    assert torch.isfinite(losses["loss"]).all()

    losses["loss"].backward()
    bert_proj_grad = model.encoder.bert_proj.weight.grad
    assert bert_proj_grad is not None
    assert torch.isfinite(bert_proj_grad).all()
    assert bert_proj_grad.abs().sum().item() > 0.0

    style_proj_grad = model.decoder.bert_global_proj[-1].weight.grad
    assert style_proj_grad is not None
    assert torch.isfinite(style_proj_grad).all()
    assert style_proj_grad.abs().sum().item() > 0.0

    model.eval()
    with torch.no_grad():
        out = model.synthesize(
            batch["text_ids"],
            batch["text_lengths"],
            n_timesteps=3,
            temperature=0.667,
            length_scale=1.0,
            cfg_scale=1.5,
            solver="midpoint",
            bert_feat=bert_feat,
        )
    assert out["mel"].shape[:2] == (b, cfg.n_mels)
    assert torch.isfinite(out["mel"]).all()


def test_multi_speaker_forward_backward_and_synthesize() -> None:
    torch.manual_seed(9)
    cfg = _tiny_model_config(vocab_size=64, n_mels=32)
    cfg.num_speakers = 4
    cfg.speaker_emb_dim = 16
    cfg.use_diff_attn = True
    cfg.use_qk_norm = True
    cfg.use_bert = True
    cfg.bert_dim = 64
    cfg.cfg_drop_prob = 0.1

    dataset = SyntheticTTSDataset(
        num_samples=4,
        vocab_size=cfg.vocab_size,
        n_mels=cfg.n_mels,
        seed=17,
        min_text_len=6,
        max_text_len=12,
        min_mel_len=20,
        max_mel_len=40,
    )
    batch = tts_collate_fn(
        [
            {**dataset[0], "speaker_id": 0},
            {**dataset[1], "speaker_id": 2},
        ]
    )
    assert "speaker_ids" in batch
    assert torch.equal(batch["speaker_ids"], torch.tensor([0, 2]))
    b, t_text = batch["text_ids"].shape
    bert_feat = torch.randn(b, cfg.bert_dim, t_text)

    model = MatchaDiT(cfg)
    assert hasattr(model, "speaker_emb")
    # Break zero-init projections so the speaker embedding receives gradients.
    torch.nn.init.normal_(model.encoder.spk_proj.weight, std=0.02)
    torch.nn.init.normal_(model.duration_predictor.spk_proj.weight, std=0.02)
    torch.nn.init.normal_(model.decoder.spk_proj[-1].weight, std=0.02)
    for block in model.decoder.blocks:
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.02)
    torch.nn.init.normal_(
        model.decoder.final_layer.adaLN_modulation[-1].weight, std=0.02
    )
    torch.nn.init.normal_(model.decoder.final_layer.linear.weight, std=0.02)

    model.train()
    losses = model.compute_loss(
        text_ids=batch["text_ids"],
        text_lengths=batch["text_lengths"],
        mel=batch["mel"],
        mel_lengths=batch["mel_lengths"],
        bert_feat=bert_feat,
        speaker_ids=batch["speaker_ids"],
    )
    assert torch.isfinite(losses["loss"]).all()
    losses["loss"].backward()

    speaker_grad = model.speaker_emb.weight.grad
    assert speaker_grad is not None
    assert torch.isfinite(speaker_grad).all()
    assert speaker_grad.abs().sum().item() > 0.0

    model.eval()
    with torch.no_grad():
        out = model.synthesize(
            batch["text_ids"],
            batch["text_lengths"],
            n_timesteps=3,
            temperature=0.667,
            length_scale=1.0,
            cfg_scale=1.5,
            solver="midpoint",
            bert_feat=bert_feat,
            speaker_ids=batch["speaker_ids"],
        )
        out_alt = model.synthesize(
            batch["text_ids"],
            batch["text_lengths"],
            n_timesteps=3,
            temperature=0.667,
            length_scale=1.0,
            cfg_scale=1.5,
            solver="midpoint",
            bert_feat=bert_feat,
            speaker_ids=torch.tensor([1, 3], dtype=torch.long),
        )
    for result in (out, out_alt):
        assert result["mel"].shape[:2] == (b, cfg.n_mels)
        assert torch.isfinite(result["mel"]).all()

    speaker_ids_for_sampler = [0, 0, 0, 0, 1, 1]
    sampler = build_speaker_balanced_sampler(
        speaker_ids_for_sampler, power=0.5
    )
    weights = sampler.weights
    assert weights.shape == (len(speaker_ids_for_sampler),)
    assert torch.allclose(
        weights[:4], torch.full((4,), 4.0**-0.5, dtype=weights.dtype)
    )
    assert torch.allclose(
        weights[4:], torch.full((2,), 2.0**-0.5, dtype=weights.dtype)
    )
    assert len(list(sampler)) == len(speaker_ids_for_sampler)


def test_differential_attention_and_backward() -> None:
    torch.manual_seed(5)
    b, t_len, dim, heads = 2, 6, 32, 4
    key_mask = torch.ones(b, 1, 1, t_len, dtype=torch.bool)
    key_mask[0, ..., 4:] = False

    for use_qk_norm in (True, False):
        attn = DifferentialAttention1D(
            dim, heads, layer_idx=0, dropout=0.0, use_qk_norm=use_qk_norm
        )

        x = torch.randn(b, t_len, dim, requires_grad=True)
        out = attn(x, attn_mask=key_mask)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()

        # Masked padding keys must not affect valid query outputs.
        x_alt = x.detach().clone()
        x_alt[0, 4:] += 5.0
        out_alt = attn(x_alt, attn_mask=key_mask)
        assert torch.allclose(out[0, :4], out_alt[0, :4], atol=1e-5, rtol=1e-5)

        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for name in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"):
            param = getattr(attn, name)
            assert param.grad is not None, f"{name} has no gradient"
            assert torch.isfinite(param.grad).all(), f"{name} gradient is not finite"
        if use_qk_norm:
            for name in ("q1_norm", "k1_norm", "q2_norm", "k2_norm"):
                norm = getattr(attn, name)
                assert norm.weight.grad is not None, f"{name} has no gradient"
                assert torch.isfinite(norm.weight.grad).all(), (
                    f"{name} gradient is not finite"
                )

        # Large-magnitude inputs must still produce finite outputs.
        attn.zero_grad(set_to_none=True)
        x_big = (x.detach() * 1e3).requires_grad_(True)
        out_big = attn(x_big, attn_mask=key_mask)
        assert torch.isfinite(out_big).all()
        if use_qk_norm:
            out_big.sum().backward()
            assert x_big.grad is not None and torch.isfinite(x_big.grad).all()
            for name in ("q1_norm", "k1_norm", "q2_norm", "k2_norm"):
                norm = getattr(attn, name)
                assert norm.weight.grad is not None, f"{name} has no gradient"
                assert torch.isfinite(norm.weight.grad).all(), (
                    f"{name} gradient is not finite"
                )

    # MatchaDiT must work with differential attention enabled and disabled.
    dataset = SyntheticTTSDataset(
        num_samples=4,
        vocab_size=64,
        n_mels=32,
        seed=11,
        min_text_len=6,
        max_text_len=10,
        min_mel_len=16,
        max_mel_len=28,
    )
    batch = tts_collate_fn([dataset[0], dataset[1]])
    for use_diff_attn in (True, False):
        torch.manual_seed(6)
        cfg = _tiny_model_config(vocab_size=64, n_mels=32)
        cfg.use_diff_attn = use_diff_attn
        model = MatchaDiT(cfg)
        model.train()
        losses = model.compute_loss(
            text_ids=batch["text_ids"],
            text_lengths=batch["text_lengths"],
            mel=batch["mel"],
            mel_lengths=batch["mel_lengths"],
        )
        assert torch.isfinite(losses["loss"]).all()
        losses["loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads
        assert all(torch.isfinite(g).all() for g in grads)


def test_matcha_dit_synthesize_euler_and_midpoint() -> None:
    torch.manual_seed(4)
    cfg = _tiny_model_config(vocab_size=64, n_mels=32)
    model = MatchaDiT(cfg).eval()

    text_ids = torch.randint(5, cfg.vocab_size, (2, 7), dtype=torch.long)
    text_lengths = torch.tensor([7, 5], dtype=torch.long)

    for solver in ("euler", "midpoint"):
        for cfg_scale in (1.0, 1.5):
            with torch.no_grad():
                out = model.synthesize(
                    text_ids,
                    text_lengths,
                    n_timesteps=3,
                    temperature=0.667,
                    length_scale=1.0,
                    cfg_scale=cfg_scale,
                    solver=solver,
                )

            assert isinstance(out, dict)
            assert "mel" in out
            mel = out["mel"]
            assert mel.dim() == 3
            assert mel.shape[0] == text_ids.shape[0]
            assert mel.shape[1] == cfg.n_mels
            assert mel.shape[2] >= 1
            assert torch.isfinite(mel).all()

            if "mel_lengths" in out:
                mel_lengths = out["mel_lengths"]
                assert mel_lengths.shape == (text_ids.shape[0],)
                assert (mel_lengths > 0).all()
                assert int(mel_lengths.max().item()) == mel.shape[2]
            if "durations" in out:
                durations = out["durations"]
                assert torch.isfinite(durations).all()
                assert (durations >= 0).all()
                for b, length in enumerate(text_lengths.tolist()):
                    assert (durations[b, :length] >= 1).all()
                    assert durations[b, length:].sum().item() == 0
            if "mu_y" in out:
                assert out["mu_y"].shape == mel.shape
                assert torch.isfinite(out["mu_y"]).all()
