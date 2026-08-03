"""Whisper backend adapters — the best inference library per machine.

Stage 1 (speech→text) has no single library that is fastest everywhere:
CTranslate2 (faster-whisper) is the best CUDA path but has no Metal backend,
and MLX is Metal-only. config.resolve_backend() picks one:

  * NVIDIA GPU (Windows/Linux)  → CT2Whisper on CUDA fp16
  * Apple-Silicon macOS         → MLXWhisper on the Metal GPU
  * everything else             → CT2Whisper on CPU int8

Both adapters expose the same surface, so TranslationEngine doesn't care
which one it holds:
    load(on_status)                             — download/load the model
    transcribe(audio_f32_16k, language, prompt) — → (text, detected_language)

`prompt` (or None) is passed as Whisper's initial_prompt — the worker builds
it from a rolling transcript tail plus a domain seed (config, D14) so each
utterance is decoded knowing what came before it.

Stage 2 (Opus-MT via CTranslate2) is not part of this abstraction — it runs
everywhere and costs ~nothing on CPU.

The heavy libraries are imported inside load(), never at module level:
faster_whisper must not be imported before config.apply_platform_shims()
(see engine.py), and mlx_whisper only exists on Apple Silicon.
"""

import numpy as np

from . import config


class CT2Whisper:
    """faster-whisper (CTranslate2) — CUDA fp16 or CPU int8."""

    def load(self, on_status):
        from faster_whisper import WhisperModel
        on_status(f"Loading Whisper {config.MODEL_NAME} "
                  f"({config.DEVICE} {config.COMPUTE_TYPE})…")
        self.model = WhisperModel(config.MODEL_NAME, device=config.DEVICE,
                                  compute_type=config.COMPUTE_TYPE)

    def transcribe(self, audio_f32, language, prompt=None):
        segments, info = self.model.transcribe(
            audio_f32,
            task="transcribe",
            language=language,     # None = auto-detect
            initial_prompt=prompt,
            beam_size=1,
            # The recorder already segments by voice activity, so Whisper's
            # internal VAD is redundant here — and it tended to clip quiet
            # first/last words off an utterance (breathy sentence endings).
            vad_filter=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return text, info.language


class MLXWhisper:
    """mlx-whisper — Apple-Silicon Metal GPU. No VAD of its own to disable;
    the recorder's segmentation covers hallucination protection the same way
    it does for CT2 (silence never reaches the model)."""

    def load(self, on_status):
        import mlx_whisper
        self._mlx = mlx_whisper
        on_status(f"Loading Whisper {config.MLX_WHISPER_REPO} on Metal…")
        # mlx_whisper loads (and downloads) lazily per repo on first call;
        # a warm-up on a hair of silence moves that cost into load time so
        # the first real utterance isn't slow.
        self._mlx.transcribe(np.zeros(1600, dtype=np.float32),
                             path_or_hf_repo=config.MLX_WHISPER_REPO,
                             language="en", fp16=True)

    def transcribe(self, audio_f32, language, prompt=None):
        result = self._mlx.transcribe(
            audio_f32,
            path_or_hf_repo=config.MLX_WHISPER_REPO,
            task="transcribe",
            language=language,     # None = auto-detect
            initial_prompt=prompt,
            fp16=True,
        )
        return result["text"].strip(), result.get("language")


def create_whisper():
    """The adapter for the backend chosen by config.resolve_backend()."""
    return MLXWhisper() if config.WHISPER_BACKEND == "mlx" else CT2Whisper()
