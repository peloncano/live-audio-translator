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

import os
import platform
import queue
import subprocess
import threading

import numpy as np
import ctranslate2
import sentencepiece as spm

from . import backends, textflow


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
        self.translator = None
        self.sp_source = None
        self.sp_target = None

    @property
    def loaded(self):
        return self.whisper is not None

    def load(self, on_status=lambda msg: None):
        """Load both models. Safe to call again (no-op)."""
        if self.whisper is None:
            whisper = backends.create_whisper()
            whisper.load(on_status)
            self.whisper = whisper  # assign only after a successful load

        if self.translator is None and os.path.isdir(config.TRANSLATOR_DIR):
            on_status(f"Loading Opus-MT es→en translator ({config.DEVICE})…")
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
        try:
            self.engine.load(self.on_status)
            if self.engine.translator is None:
                self.on_status("Translator model missing — run setup_translator.py. "
                               "Transcript-only mode.")
            ready = (f"Device: {device_name()}  |  Whisper {config.MODEL_NAME} "
                     f"({config.BACKEND_DESC}) + Opus-MT ({config.DEVICE} "
                     f"{config.COMPUTE_TYPE})  —  listening…")
            self.on_status(ready)

            # Rolling transcript tail fed back to Whisper as initial_prompt,
            # and transcript held back from translation until sentences
            # complete (both D14 — accuracy on continuous speech).
            context = ""
            pending = ""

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
                elif lang in config.TRANSLATABLE and self.engine.translator is not None:
                    pending += (" " if pending else "") + text
                    ready_text = take_translatable()
                    if ready_text:
                        translation = self.engine.translate_text(ready_text)
                self.on_result(text, translation, lang)

            # Stop: translate whatever sentence fragment is still buffered so
            # the last words reach the translation pane too.
            leftover = take_translatable(force=True)
            if leftover and self.engine.translator is not None:
                self.on_result(None, self.engine.translate_text(leftover), None)

        except Exception as e:  # CUDA/cuDNN failure, OOM, model load error...
            self.on_fatal(e)
