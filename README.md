# Matcha-DiT-Vocos

A compact PyTorch text-to-speech pipeline combining **Matcha-TTS**-style
conditional flow matching (OT-CFM), a **1D Diffusion Transformer (DiT)** backbone
with **adaLN-Zero** conditioning and **RoPE** attention, and the **Vocos**
24 kHz mel-to-waveform vocoder, trained on **LJSpeech-1.1**.

## Architecture

- **Text frontend (`matcha_dit.text`)**: `EnglishTokenizer` maps text to
  ARPAbet phonemes via `g2p_en` (CMUdict), with a character fallback. Optional
  blank tokens are interleaved between symbols as in Matcha-TTS.
- **Acoustic encoder (`matcha_dit.encoder`)**: Token embedding + masked Conv1d
  prenet + RoPE transformer blocks produce a text memory `h` and a prior mean
  `mu_x`. A lightweight Conv1d `DurationPredictor` predicts log durations.
- **Alignment (`matcha_dit.mas`)**: Exact monotonic alignment search (MAS)
  computes token-to-frame alignments during training; durations are expanded
  monotonically during synthesis.
- **DiT decoder (`matcha_dit.dit`)**: `DiTVelocityEstimator` predicts the
  OT-CFM velocity field `v(x_t, mu_y, t)` with a 1D DiT stack. Each `DiTBlock`
  uses adaLN-Zero modulation, RoPE self-attention, and a SwiGLU-style GELU MLP;
  `FinalDiTLayer` and adaLN projections are zero-initialized so the initial
  velocity is exactly zero. Padding is masked throughout.
- **Flow matching (`matcha_dit.model`)**: `MatchaDiT.compute_loss` combines
  diffusion/velocity loss, prior alignment loss, and duration loss. Classifier-free
  guidance is supported by randomly dropping the conditioning during training
  and using `cfg_scale` during inference. `MatchaDiT.synthesize` integrates the
  learned flow with Euler or midpoint solvers.
- **Mel frontend / vocoder (`matcha_dit.audio`, `matcha_dit.vocoder`)**:
  24 kHz, 100-bin log-mel spectrograms (hop 256, n_fft 1024) normalized with
  mean `-1.5` / std `2.0`, decoded to audio by `charactr/vocos-mel-24khz`
  through `VocosVocoder`.

## Installation

Python >= 3.10 is required.

```bash
git clone https://github.com/your-username/ttsai.git
cd ttsai
pip install -e ".[dev]"
```

Download NLTK data used by `g2p_en`:

```bash
python - <<'PY'
import nltk
for pkg in ("punkt", "averaged_perceptron_tagger_eng", "cmudict"):
    nltk.download(pkg)
PY
```

For LJSpeech training, download and extract
[LJSpeech-1.1](https://keithito.com/LJ-Speech-Dataset/) so that
`data/LJSpeech-1.1/metadata.csv` and `data/LJSpeech-1.1/wavs/` exist.

## Local smoke test

Run the unit test suite (CPU only, uses `SyntheticTTSDataset`):

```bash
PYTHONPATH=src pytest -q
```

Quick synthetic training + inference smoke test on CPU:

```bash
# Train a tiny model on synthetic data for a few steps.
python scripts/train.py --synthetic --max-steps 2 --batch-size 2 \
    --output-dir outputs_smoke --mixed-precision no --num-workers 0

# Synthesize from the saved checkpoint.
python scripts/infer.py \
    --checkpoint outputs_smoke/checkpoints/latest.pt \
    --text "Hello from Matcha DiT Vocos." \
    --output outputs_smoke/sample.wav
```

## Google Colab GPU training

Open `notebooks/train_colab.ipynb` in Google Colab and select a GPU runtime
(T4, L4, or A100). The notebook handles environment setup, optional Google
Drive mounting, LJSpeech-1.1 download/verification, sanity checks, training,
and synthesis with Vocos + inline audio playback.

Training can also be launched directly:

```bash
# T4: no native bf16, use fp16 with loss scaling.
python scripts/train.py \
    --data-dir data/LJSpeech-1.1 \
    --output-dir outputs \
    --batch-size 16 \
    --max-steps 50000 \
    --mixed-precision fp16

# L4 / A100: bf16 is faster and more stable.
python scripts/train.py \
    --data-dir data/LJSpeech-1.1 \
    --output-dir outputs \
    --batch-size 16 \
    --max-steps 50000 \
    --mixed-precision bf16
```

Resume from the latest checkpoint with `--resume outputs/checkpoints/latest.pt`.
Add `--eval-vocoder` to periodically save evaluation audio samples.

## CLI inference

`scripts/infer.py` loads the model config stored in the checkpoint (or a sibling
`config.json`), downloads/loads Vocos, and writes a 24 kHz WAV file:

```bash
python scripts/infer.py \
    --checkpoint outputs/checkpoints/latest.pt \
    --text "The quick brown fox jumps over the lazy dog." \
    --output outputs/sample.wav \
    --solver midpoint \
    --n-timesteps 10 \
    --cfg-scale 1.5 \
    --temperature 0.667 \
    --length-scale 1.0 \
    --device auto
```

Use `--solver euler` for the faster first-order solver. `--cfg-scale 1.0`
disables classifier-free guidance; values around `1.5` trade diversity for
conditioning adherence.
