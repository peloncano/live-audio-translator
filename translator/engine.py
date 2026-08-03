"""The two-stage pipeline and its worker thread.

Stage 1: Whisper large-v3-turbo TRANSCRIBES the spoken language.
         (turbo was distilled without the translate task, so translation is
          done separately rather than asking Whisper for it.)
Stage 2: Opus-MT es->en (CTranslate2) translates the transcript.

Both stages run on the backend picked by config.resolve_backend():
CUDA fp16 where an NVIDIA GPU exists, otherwise CPU int8.
"""

from . import config

config.apply_platform_shims()  # MUST precede the faster_whisper import
config.resolve_backend()       # MUST follow the shims (CUDA probing)

import os
import platform
import queue
import subprocess
import threading

import numpy as np
import ctranslate2
import sentencepiece as spm
from faster_whisper import WhisperModel


def device_name():
    """Best-effort human-readable device name (proof of where inference runs)."""
    if config.DEVICE != "cuda":
        return f"CPU ({platform.machine()})"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        name = out.stdout.strip().splitlines()[0].strip()
        if name:
            return name
    except Exception:
        pass
    return "CUDA device 0"


class TranslationEngine:
    """Owns both models. Loading is deferred so app startup stays instant."""

    def __init__(self):
        self.whisper = None
        self.translator = None
        self.sp_source = None
        self.sp_target = None

    @property
    def loaded(self):
        return self.whisper is not None

    def load(self, on_status=lambda msg: None):
        """Load both models onto the GPU. Safe to call again (no-op)."""
        if self.whisper is None:
            on_status(f"Loading Whisper {config.MODEL_NAME} on GPU…")
            self.whisper = WhisperModel(
                config.MODEL_NAME, device=config.DEVICE,
                compute_type=config.COMPUTE_TYPE)

        if self.translator is None and os.path.isdir(config.TRANSLATOR_DIR):
            on_status("Loading Opus-MT es→en translator on GPU…")
            self.translator = ctranslate2.Translator(
                config.TRANSLATOR_DIR, device=config.DEVICE,
                compute_type=config.COMPUTE_TYPE)
            self.sp_source = spm.SentencePieceProcessor(
                os.path.join(config.TRANSLATOR_DIR, "source.spm"))
            self.sp_target = spm.SentencePieceProcessor(
                os.path.join(config.TRANSLATOR_DIR, "target.spm"))

    def translate_text(self, text):
        """Source-language text -> English text, on the GPU (~50-150 ms)."""
        tokens = self.sp_source.encode(text, out_type=str) + ["</s>"]
        results = self.translator.translate_batch([tokens], beam_size=2)
        pieces = [p for p in results[0].hypotheses[0] if p != "</s>"]
        return self.sp_target.decode(pieces)

    def process_chunk(self, audio_f32, language):
        """One audio chunk -> (transcript, translation-or-None, lang) or None.

        language: fixed ISO code, or None for auto-detect.
        """
        # Fast path: skip chunks with no audible signal at all
        if float(np.abs(audio_f32).max()) < config.SILENCE_PEAK:
            return None

        segments, info = self.whisper.transcribe(
            audio_f32,
            task="transcribe",
            language=language,     # None = auto-detect
            beam_size=1,
            # The recorder already segments by voice activity, so Whisper's
            # internal VAD is redundant here — and it tended to clip quiet
            # first/last words off an utterance (breathy sentence endings).
            vad_filter=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return None

        lang = language or info.language
        translation = None
        if lang == "en":
            translation = text  # already English: mirror the transcript
        elif lang in config.TRANSLATABLE and self.translator is not None:
            translation = self.translate_text(text)

        return text, translation, lang


class InferenceWorker(threading.Thread):
    """Pops audio chunks off the queue and runs them through the engine.

    Runs as a daemon thread so the UI never blocks. Results are delivered
    through callbacks (which must themselves be thread-safe — the GUI
    marshals onto the Tk main thread with .after()).
    """

    def __init__(self, engine, audio_queue, stop_event, language,
                 on_status, on_result, on_fatal):
        super().__init__(daemon=True)
        self.engine = engine
        self.audio_queue = audio_queue
        self.stop_event = stop_event
        self.language = language       # ISO code or None (auto-detect)
        self.on_status = on_status     # callback(str)
        self.on_result = on_result     # callback(text, translation|None, lang)
        self.on_fatal = on_fatal       # callback(Exception) — worker is dead

    def run(self):
        try:
            self.engine.load(self.on_status)
            if self.engine.translator is None:
                self.on_status("Translator model missing — run setup_translator.py. "
                               "Transcript-only mode.")
            ready = (f"Device: {device_name()}  |  Whisper {config.MODEL_NAME} + Opus-MT "
                     f"on {config.DEVICE} ({config.COMPUTE_TYPE})  —  listening…")
            self.on_status(ready)

            while not self.stop_event.is_set():
                try:
                    raw = self.audio_queue.get(timeout=0.25)
                except queue.Empty:
                    continue

                # Int16 bytes -> normalized float32 in [-1.0, 1.0]
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                result = self.engine.process_chunk(audio, self.language)
                if result is None:
                    continue

                text, translation, lang = result
                if self.language is None and lang:
                    name = config.LANG_CODE_TO_NAME.get(lang, lang)
                    self.on_status(f"{ready.split('—')[0]}—  detected: {name}")
                self.on_result(text, translation, lang)

        except Exception as e:  # CUDA/cuDNN failure, OOM, model load error...
            self.on_fatal(e)
