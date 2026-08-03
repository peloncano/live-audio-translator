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

import os
import threading
import time

import numpy as np

from . import config


def _dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def download_with_progress(repo_id, on_status, label):
    """Pre-download an HF repo, reporting byte progress to the status bar.

    Exists because the app once sat silently on a 0-byte stalled download
    with the UI stuck at "Loading…" (D16). Progress is measured by polling
    the repo's cache folder; if it stops growing for DOWNLOAD_STALL_SECONDS
    the load fails with actionable guidance instead of hanging forever.
    Already-cached models return in milliseconds.
    """
    from huggingface_hub import constants as hf_constants
    from huggingface_hub import snapshot_download

    folder = os.path.join(hf_constants.HF_HUB_CACHE,
                          "models--" + repo_id.replace("/", "--"))
    outcome = {}

    def work():
        try:
            outcome["path"] = snapshot_download(repo_id)
        except Exception as e:
            outcome["error"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    last_size, last_change = -1, time.time()
    while t.is_alive():
        t.join(2.0)
        size = _dir_size(folder)
        if size != last_size:
            last_size, last_change = size, time.time()
            on_status(f"Downloading {label}…  {size / 1e6:.0f} MB")
        elif time.time() - last_change > config.DOWNLOAD_STALL_SECONDS:
            # The download thread is left running (daemon); if it recovers,
            # the next Start resumes from the cached bytes.
            raise RuntimeError(
                f"Download of {label} stalled at {size / 1e6:.0f} MB. "
                "Check the internet connection and press Start again to resume.")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("path")


class CT2Whisper:
    """faster-whisper (CTranslate2) — CUDA fp16 or CPU int8."""

    def load(self, on_status):
        from faster_whisper import WhisperModel
        try:
            # Pre-download with progress + stall detection (D16); _MODELS
            # maps the short name to its HF repo. Unknown names (local
            # paths, future models) fall through to WhisperModel's own
            # downloader.
            from faster_whisper.utils import _MODELS
            repo = _MODELS.get(config.MODEL_NAME)
            if repo:
                download_with_progress(repo, on_status,
                                       f"Whisper {config.MODEL_NAME}")
        except ImportError:
            pass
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
        download_with_progress(config.MLX_WHISPER_REPO, on_status,
                               f"Whisper {config.MLX_WHISPER_REPO}")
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
