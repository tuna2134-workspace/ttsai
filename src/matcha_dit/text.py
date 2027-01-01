from __future__ import annotations

import re
import unicodedata

SPECIAL_TOKENS: list[str] = ["<pad>", "<unk>", "<bos>", "<eos>", "<blank>"]

PUNCTUATION: list[str] = [" ", "!", ",", "-", ".", ":", ";", "?", "'"]

LETTERS: list[str] = list("abcdefghijklmnopqrstuvwxyz")

# CMUdict ARPAbet phoneme inventory (39 base phonemes).
_VOWEL_BASES: list[str] = [
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
]
_CONSONANT_BASES: list[str] = [
    "B",
    "CH",
    "D",
    "DH",
    "F",
    "G",
    "HH",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
]

VOWEL_PHONEMES: list[str] = [
    f"{v}{stress}" for v in _VOWEL_BASES for stress in (0, 1, 2)
]
CONSONANT_PHONEMES: list[str] = list(_CONSONANT_BASES)
PHONEMES: list[str] = sorted(VOWEL_PHONEMES + CONSONANT_PHONEMES)

SYMBOLS: list[str] = SPECIAL_TOKENS + PUNCTUATION + LETTERS + PHONEMES

_QUOTE_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2032": "'",
    "\u2033": '"',
    "`": "'",
}
_DASH_CHARS = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"


class EnglishTokenizer:
    """Tokenizer supporting ARPAbet phonemes (via g2p_en) or character fallback."""

    def __init__(self, use_phonemes: bool = True) -> None:
        self.symbol_to_id: dict[str, int] = {
            sym: idx for idx, sym in enumerate(SYMBOLS)
        }
        self.id_to_symbol: dict[int, str] = {
            idx: sym for idx, sym in enumerate(SYMBOLS)
        }
        self.pad_id: int = self.symbol_to_id["<pad>"]
        self.unk_id: int = self.symbol_to_id["<unk>"]
        self.bos_id: int = self.symbol_to_id["<bos>"]
        self.eos_id: int = self.symbol_to_id["<eos>"]
        self.blank_id: int = self.symbol_to_id["<blank>"]

        self.use_phonemes: bool = bool(use_phonemes)
        self._g2p = None
        self._g2p_failed: bool = not self.use_phonemes

        self._phoneme_to_id: dict[str, int] = {
            p.upper(): self.symbol_to_id[p] for p in PHONEMES
        }
        self._char_to_id: dict[str, int] = {
            c: self.symbol_to_id[c] for c in LETTERS + PUNCTUATION
        }

    @property
    def vocab_size(self) -> int:
        return len(SYMBOLS)

    def _get_g2p(self):
        """Lazily initialize g2p_en.G2p, falling back gracefully on failure."""
        if self._g2p_failed or not self.use_phonemes:
            return None
        if self._g2p is None:
            try:
                from g2p_en import G2p

                self._g2p = G2p()
            except Exception:
                self._g2p = None
                self._g2p_failed = True
                self.use_phonemes = False
        return self._g2p

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
        # Normalize unicode punctuation such as curly quotes and dashes.
        text = unicodedata.normalize("NFKC", text)
        for src, dst in _QUOTE_MAP.items():
            text = text.replace(src, dst)
        for ch in _DASH_CHARS:
            text = text.replace(ch, "-")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _char_tokens(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text.lower():
            if ch in self._char_to_id:
                ids.append(self._char_to_id[ch])
            else:
                ids.append(self.unk_id)
        return ids

    def _phoneme_tokens(self, text: str) -> list[int] | None:
        g2p = self._get_g2p()
        if g2p is None:
            return None
        try:
            tokens = g2p(text)
        except Exception:
            self._g2p_failed = True
            self.use_phonemes = False
            return None

        ids: list[int] = []
        for tok in tokens:
            tok = tok.strip() if tok != " " else tok
            if tok == "":
                continue
            upper = tok.upper()
            if upper in self._phoneme_to_id:
                ids.append(self._phoneme_to_id[upper])
            elif tok in self._char_to_id:
                ids.append(self._char_to_id[tok])
            elif tok.lower() in self._char_to_id:
                ids.append(self._char_to_id[tok.lower()])
            else:
                ids.append(self.unk_id)
        return ids

    def encode(self, text: str, add_blank: bool = True) -> list[int]:
        cleaned = self.clean_text(text)

        ids: list[int] | None = None
        if self.use_phonemes:
            ids = self._phoneme_tokens(cleaned)
        if ids is None:
            ids = self._char_tokens(cleaned)

        if add_blank:
            out: list[int] = [self.blank_id]
            for token_id in ids:
                out.append(token_id)
                out.append(self.blank_id)
            return out
        return ids

    def decode(self, ids: list[int]) -> str:
        tokens: list[str] = []
        for idx in ids:
            if idx == self.pad_id or idx == self.blank_id:
                continue
            sym = self.id_to_symbol.get(int(idx))
            if sym is None:
                continue
            if sym in ("<bos>", "<eos>"):
                continue
            tokens.append(sym)
        if self.use_phonemes and any(t in self._phoneme_to_id for t in tokens):
            return " ".join(tokens)
        return "".join(tokens)


# ---------------------------------------------------------------------------
# Japanese (pyopenjtalk) frontend, following ttslearn ch10 / Kurihara (2021).
# ---------------------------------------------------------------------------

JA_PROSODY: list[str] = ["^", "$", "?", "_", "#", "[", "]"]

JA_PHONEMES: list[str] = [
    "a",
    "i",
    "u",
    "e",
    "o",
    "A",
    "I",
    "U",
    "E",
    "O",
    "N",
    "cl",
    "pau",
    "k",
    "ky",
    "kw",
    "g",
    "gy",
    "gw",
    "s",
    "sh",
    "z",
    "j",
    "t",
    "ts",
    "ty",
    "ch",
    "d",
    "dy",
    "n",
    "ny",
    "h",
    "hy",
    "f",
    "b",
    "by",
    "p",
    "py",
    "m",
    "my",
    "y",
    "r",
    "ry",
    "w",
    "v",
]

JA_SYMBOLS: list[str] = SPECIAL_TOKENS + JA_PROSODY + JA_PHONEMES

try:
    import pyopenjtalk
except Exception:  # pragma: no cover - optional dependency
    pyopenjtalk = None


def numeric_feature_by_regex(regex: str, s: str) -> int:
    """Return the first captured integer in ``s`` matching ``regex``, or -50."""
    match = re.search(regex, s)
    if match is None:
        return -50
    return int(match.group(1))


def pp_symbols(
    labels: list[str], drop_unvoiced_vowels: bool = True
) -> list[str]:
    """Convert full-context labels into a phoneme/prosody symbol sequence."""
    pp: list[str] = []
    n_labels = len(labels)

    for n in range(n_labels):
        lab_curr = labels[n]

        # Extract phoneme identity p3.
        p3 = re.search(r"\-(.*?)\+", lab_curr).group(1)

        if drop_unvoiced_vowels and p3 in "AEIOU":
            p3 = p3.lower()

        if p3 == "sil":
            if n == 0:
                pp.append("^")
            elif n == n_labels - 1:
                e3 = numeric_feature_by_regex(r"!(\d+)_", lab_curr)
                pp.append("?" if e3 == 1 else "$")
            continue
        elif p3 == "pau":
            pp.append("_")
            continue
        else:
            pp.append(p3)

        # Prosodic features.
        a1 = numeric_feature_by_regex(r"/A:([0-9\-]+)\+", lab_curr)
        a2 = numeric_feature_by_regex(r"\+(\d+)\+", lab_curr)
        a3 = numeric_feature_by_regex(r"\+(\d+)/", lab_curr)
        f1 = numeric_feature_by_regex(r"/F:(\d+)_", lab_curr)

        a2_next = (
            numeric_feature_by_regex(r"\+(\d+)\+", labels[n + 1])
            if n + 1 < n_labels
            else -50
        )

        # Accent phrase boundary.
        if a3 == 1 and a2_next == 1 and p3 in "aeiouAEIOUNcl":
            pp.append("#")
        # Pitch fall.
        elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:
            pp.append("]")
        # Pitch rise.
        elif a2 == 1 and a2_next == 2:
            pp.append("[")

    return pp


class JapaneseTokenizer:
    """Japanese tokenizer using pyopenjtalk full-context labels."""

    def __init__(self, drop_unvoiced_vowels: bool = True) -> None:
        self.symbol_to_id: dict[str, int] = {
            sym: idx for idx, sym in enumerate(JA_SYMBOLS)
        }
        self.id_to_symbol: dict[int, str] = {
            idx: sym for idx, sym in enumerate(JA_SYMBOLS)
        }
        self.pad_id: int = self.symbol_to_id["<pad>"]
        self.unk_id: int = self.symbol_to_id["<unk>"]
        self.bos_id: int = self.symbol_to_id["<bos>"]
        self.eos_id: int = self.symbol_to_id["<eos>"]
        self.blank_id: int = self.symbol_to_id["<blank>"]
        self.drop_unvoiced_vowels: bool = bool(drop_unvoiced_vowels)

    @property
    def vocab_size(self) -> int:
        return len(JA_SYMBOLS)

    def _symbols_to_ids(self, symbols: list[str]) -> list[int]:
        return [
            self.symbol_to_id.get(sym, self.unk_id) for sym in symbols
        ]

    def encode(self, text: str, add_blank: bool = True) -> list[int]:
        module = pyopenjtalk
        if module is None:
            import pyopenjtalk as module
        labels = module.extract_fullcontext(text)
        symbols = pp_symbols(
            labels, drop_unvoiced_vowels=self.drop_unvoiced_vowels
        )
        ids = self._symbols_to_ids(symbols)
        if add_blank:
            out: list[int] = [self.blank_id]
            for token_id in ids:
                out.append(token_id)
                out.append(self.blank_id)
            return out
        return ids

    def decode(self, ids: list[int]) -> str:
        tokens: list[str] = []
        for idx in ids:
            if idx == self.pad_id or idx == self.blank_id:
                continue
            sym = self.id_to_symbol.get(int(idx))
            if sym is None:
                continue
            if sym in ("<bos>", "<eos>"):
                continue
            tokens.append(sym)
        return " ".join(tokens)


def create_tokenizer(language: str = "en") -> EnglishTokenizer | JapaneseTokenizer:
    """Create a language-appropriate tokenizer ('en' or 'ja')."""
    lang = language.lower().strip()
    if lang in ("ja", "jp", "japanese"):
        return JapaneseTokenizer()
    if lang in ("en", "english"):
        return EnglishTokenizer()
    raise ValueError(f"Unsupported language: {language!r}")
