"""Stage-2 (translation) model adapters — same pattern as backends.py (D15).

Opus-MT es→en was the original translator; it's small and literal (misses
idioms, guesses pronouns). NLLB and MADLAD are drop-in CTranslate2 upgrades
that also translate MANY languages → English, collapsing the old
one-converted-model-per-language mechanism.

All adapters share one surface, so the engine doesn't care which it holds:
    name                          — human-readable, for the status bar
    sources                       — set of ISO codes it can translate → en
    load(on_status)               — load onto config.DEVICE
    translate(text, src_lang)     — source text → English text

Model selection: config.TRANSLATOR_MODEL ("auto" picks the best installed
model within this machine's latency budget — see resolve_model()); the
TRANSLATOR_MT env var overrides. Models are converted into models/ by
setup_translator.py (see README).
"""

import os

import ctranslate2
import sentencepiece as spm

from . import config


class OpusMT:
    """Helsinki-NLP opus-mt-es-en — lightweight fallback, Spanish only."""

    name = "Opus-MT es→en"
    sources = {"es"}

    def load(self, on_status):
        model_dir = config.MT_MODEL_DIRS["opus-mt"]
        on_status(f"Loading {self.name} ({config.DEVICE})…")
        self.tr = ctranslate2.Translator(model_dir, device=config.DEVICE,
                                         compute_type=config.COMPUTE_TYPE)
        self.sp_source = spm.SentencePieceProcessor(
            os.path.join(model_dir, "source.spm"))
        self.sp_target = spm.SentencePieceProcessor(
            os.path.join(model_dir, "target.spm"))

    def translate(self, text, src_lang):
        tokens = self.sp_source.encode(text, out_type=str) + ["</s>"]
        results = self.tr.translate_batch([tokens], beam_size=2)
        pieces = [p for p in results[0].hypotheses[0] if p != "</s>"]
        return self.sp_target.decode(pieces)


class NLLB:
    """facebook/nllb-200-distilled-600M — many→en, good quality, fast on CPU."""

    name = "NLLB-200-600M"
    # ISO code (config.LANGUAGES) → NLLB/FLORES language token
    CODES = {
        "es": "spa_Latn", "en": "eng_Latn", "pt": "por_Latn", "fr": "fra_Latn",
        "de": "deu_Latn", "it": "ita_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan",
        "ko": "kor_Hang", "ru": "rus_Cyrl", "ar": "arb_Arab",
    }
    sources = set(CODES) - {"en"}

    def load(self, on_status):
        model_dir = config.MT_MODEL_DIRS["nllb-600m"]
        on_status(f"Loading {self.name} ({config.DEVICE})…")
        self.tr = ctranslate2.Translator(model_dir, device=config.DEVICE,
                                         compute_type=config.COMPUTE_TYPE)
        self.sp = spm.SentencePieceProcessor(
            os.path.join(model_dir, "tokenizer.spm"))

    def translate(self, text, src_lang):
        tokens = ([self.CODES[src_lang]]
                  + self.sp.encode(text, out_type=str) + ["</s>"])
        results = self.tr.translate_batch([tokens], beam_size=2,
                                          target_prefix=[["eng_Latn"]])
        pieces = [p for p in results[0].hypotheses[0]
                  if p not in ("eng_Latn", "</s>")]
        return self.sp.decode(pieces)


class MADLAD:
    """google/madlad400-3b-mt — best local MT quality; T5-style <2en> prefix."""

    name = "MADLAD-400-3B"
    sources = set(NLLB.CODES) - {"en"}  # covers far more; these are what the UI offers

    def load(self, on_status):
        model_dir = config.MT_MODEL_DIRS["madlad-3b"]
        on_status(f"Loading {self.name} ({config.DEVICE})…")
        self.tr = ctranslate2.Translator(model_dir, device=config.DEVICE,
                                         compute_type=config.COMPUTE_TYPE)
        self.sp = spm.SentencePieceProcessor(
            os.path.join(model_dir, "tokenizer.spm"))

    def translate(self, text, src_lang):
        tokens = self.sp.encode(f"<2en> {text}", out_type=str) + ["</s>"]
        results = self.tr.translate_batch([tokens], beam_size=2)
        pieces = [p for p in results[0].hypotheses[0] if p != "</s>"]
        return self.sp.decode(pieces)


ADAPTERS = {"opus-mt": OpusMT, "nllb-600m": NLLB, "madlad-3b": MADLAD}


def installed_models():
    """Model keys whose converted directory exists under models/."""
    return [k for k, d in config.MT_MODEL_DIRS.items() if os.path.isdir(d)]


def resolve_model():
    """Model key to use, or None when nothing is converted yet.

    "auto" prefers quality within this machine's latency budget: MADLAD-3B
    only where CUDA makes it comfortably real-time; NLLB-600M is the CPU/
    Apple-Silicon default (3B on CPU is unproven for live use — benchmark
    with tests/bench_translation.py before forcing it via TRANSLATOR_MT).
    """
    installed = installed_models()
    choice = (os.environ.get("TRANSLATOR_MT", "").strip().lower()
              or config.TRANSLATOR_MODEL)
    if choice != "auto":
        if choice in installed:
            return choice
        return None if not installed else installed[0]
    if config.DEVICE == "cuda":
        order = ("madlad-3b", "nllb-600m", "opus-mt")
    else:
        order = ("nllb-600m", "opus-mt", "madlad-3b")
    for key in order:
        if key in installed:
            return key
    return None


def available_sources():
    """Source languages the currently-resolved model can translate → en.
    Class attribute — safe to call without loading any model (GUI hints)."""
    key = resolve_model()
    return ADAPTERS[key].sources if key else set()


def create_translator(key=None):
    """Adapter instance for `key` (default: resolve_model()), or None."""
    key = key or resolve_model()
    return ADAPTERS[key]() if key else None
