"""The two-stage pipeline and its worker thread.

Stage 1: Whisper large-v3-turbo TRANSCRIBES the spoken language, through the
         per-platform backend adapter in backends.py (CUDA fp16, Apple Metal,
         or CPU int8 — whichever is best on this machine).
         (turbo was distilled without the translate task, so translation is
          done separately rather than asking Whisper for it.)
Stage 2: Opus-MT es->en (CTranslate2) translates the transcript.
"""

from . import config

config.apply_platform_shims()  # MUST precede any faster_whisper import
config.resolve_backend()       # MUST follow the shims (CUDA probing)

import platform
import queue
import subprocess
import threading
import time

import numpy as np

from . import backends, mt, textflow


def device_name():
    """Best-effort human-readable device name (proof of where inference runs)."""
    if config.WHISPER_BACKEND == "mlx":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=5)
            chip = out.stdout.strip()
            if chip:
                return f"{chip} GPU (Metal)"
        except Exception:
            pass
        return "Apple GPU (Metal)"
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
        self.mt = None

    @property
    def loaded(self):
        return self.whisper is not None

    def load(self, on_status=lambda msg: None):
        """Load both models. Safe to call again (no-op)."""
        if self.whisper is None:
            whisper = backends.create_whisper()
            whisper.load(on_status)
            self.whisper = whisper  # assign only after a successful load

        if self.mt is None:
            translator = mt.create_translator()
            if translator is not None:
                translator.load(on_status)
                self.mt = translator

    def reset(self):
        """Drop both models so the next load() starts fresh (worker retry
        after a fatal inference error — D16)."""
        self.whisper = None
        self.mt = None

    def can_translate(self, lang):
        return self.mt is not None and lang in self.mt.sources

    def translate_text(self, text, src_lang):
        """Source-language text -> English text (~50-300 ms warm)."""
        return self.mt.translate(text, src_lang)

    def transcribe_chunk(self, audio_f32, language, prompt=None):
        """One audio chunk -> (transcript, lang) or None.

        language: fixed ISO code, or None for auto-detect. prompt: Whisper
        initial_prompt (rolling context — built by the worker, D14).
        Translation is orchestrated by InferenceWorker, which buffers
        transcripts until whole sentences are available.
        """
        # Fast path: skip chunks with no audible signal at all
        if float(np.abs(audio_f32).max()) < config.SILENCE_PEAK:
            return None

        text, detected = self.whisper.transcribe(audio_f32, language, prompt)
        if not text:
            return None
        return text, (language or detected)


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
        # One automatic recovery attempt after a fatal engine error (D16):
        # reload the models and keep going; a second failure surfaces.
        for attempt in (1, 2):
            try:
                self._session()
                return
            except Exception as e:  # CUDA/cuDNN failure, OOM, model load error...
                if attempt == 1 and not self.stop_event.is_set():
                    self.on_status(f"Engine error: {e} — reloading models and "
                                   "retrying…")
                    try:
                        self.engine.reset()
                    except Exception:
                        pass
                    time.sleep(2)
                else:
                    self.on_fatal(e)
                    return

    def _session(self):
        self.engine.load(self.on_status)
        if self.engine.mt is None:
            self.on_status("Translator model missing — run setup_translator.py. "
                           "Transcript-only mode.")
        mt_name = self.engine.mt.name if self.engine.mt else "no translator"
        ready = (f"Device: {device_name()}  |  Whisper {config.MODEL_NAME} "
                 f"({config.BACKEND_DESC}) + {mt_name} ({config.DEVICE} "
                 f"{config.COMPUTE_TYPE})  —  listening…")
        self.on_status(ready)

        # Rolling transcript tail fed back to Whisper as initial_prompt,
        # and transcript held back from translation until sentences
        # complete (both D14 — accuracy on continuous speech).
        context = ""
        pending = ""
        pending_lang = None

        def take_translatable(force=False):
            """Complete sentences from the pending buffer (or all of it
            when forced / oversized), removing what's taken."""
            nonlocal pending
            complete, rest = textflow.split_sentences(pending)
            if not complete and (force or len(pending) > config.MAX_PENDING_CHARS):
                complete, rest = pending.strip(), ""
            if complete:
                pending = rest
            return complete

        while not self.stop_event.is_set():
            try:
                raw = self.audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            # Int16 bytes -> normalized float32 in [-1.0, 1.0]
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            seed = config.DOMAIN_PROMPTS.get(self.language, "")
            result = self.engine.transcribe_chunk(
                audio, self.language, f"{seed} {context}".strip() or None)
            if result is None:
                continue

            text, lang = result
            context = " ".join((context + " " + text)
                               .split()[-config.CONTEXT_WORDS:])
            if self.language is None and lang:
                name = config.LANG_CODE_TO_NAME.get(lang, lang)
                self.on_status(f"{ready.split('—')[0]}—  detected: {name}")

            translation = None
            if lang == "en":
                translation = text  # already English: mirror the transcript
            elif self.engine.can_translate(lang):
                pending += (" " if pending else "") + text
                pending_lang = lang
                ready_text = take_translatable()
                if ready_text:
                    translation = self.engine.translate_text(ready_text, lang)
            self.on_result(text, translation, lang)

        # Stop: translate whatever sentence fragment is still buffered so
        # the last words reach the translation pane too.
        leftover = take_translatable(force=True)
        if leftover and self.engine.can_translate(pending_lang):
            self.on_result(
                None, self.engine.translate_text(leftover, pending_lang), None)
