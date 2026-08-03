"""The CustomTkinter desktop window — wires audio, engine, and web server.

Threading rules: worker threads never touch Tk directly; every UI update is
marshalled onto the main thread with .after(). The web server broadcast is
thread-safe and can be called from any thread.
"""

import queue
import sys
import threading
import time

import customtkinter as ctk

from . import audio, config, mt, store, webserver
from .engine import TranslationEngine, InferenceWorker


class LiveTranslatorApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        # ------------------------- Window / theme -------------------------
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        self.title(f"Live Audio Translator  —  Whisper turbo + Opus-MT "
                   f"({config.BACKEND_DESC})")
        self.geometry("1100x660")
        self.minsize(820, 460)

        # ------------------------- Runtime state --------------------------
        self.engine = TranslationEngine()
        self.stop_event = threading.Event()
        self.audio_queue = queue.Queue()
        self.recorder = None
        self.infer_worker = None
        self.monitor = None
        self.monitor_stop_event = threading.Event()
        self.running = False
        self._level_pending = False   # coalesce meter updates on the UI thread
        self._last_alive = time.time()  # last worker signal (watchdog, D16)
        self._last_voice = 0.0          # last time the mic heard speech

        # Persistence: sermons + settings survive restarts (D16). Failures
        # never block the app — worst case we run without an archive.
        try:
            self.store = store.Store(config.DB_PATH)
        except Exception:
            self.store = None

        self.input_devices = audio.list_input_devices()

        # ------------------------- Web server -----------------------------
        self.server = webserver.TranscriptServer(config.WEB_PORT)
        share_note = "Web sharing unavailable"
        try:
            self.server.start()
            share_note = (f"Phones on your Wi-Fi:  http://{webserver.lan_ip()}:"
                          f"{config.WEB_PORT}   (input only: /input   ·   "
                          f"translation only: /translation)")
        except OSError as e:
            self.server = None
            share_note = f"Web sharing disabled — port {config.WEB_PORT} unavailable ({e})"

        # --------------------------- Top bar ------------------------------
        top_bar = ctk.CTkFrame(self, corner_radius=10)
        top_bar.pack(side="top", fill="x", padx=10, pady=10)

        ctk.CTkLabel(top_bar, text="Input Device:").pack(side="left", padx=(12, 6), pady=10)

        device_labels = list(self.input_devices.keys()) or ["<no input devices found>"]
        # Restore the last-used device/language when still valid (D16)
        saved_device = self._get_saved("device_label")
        self.device_var = ctk.StringVar(
            value=saved_device if saved_device in device_labels else device_labels[0])
        self.device_menu = ctk.CTkOptionMenu(
            top_bar, variable=self.device_var, values=device_labels, width=300,
            command=self._on_device_change)
        self.device_menu.pack(side="left", padx=6, pady=10)

        ctk.CTkLabel(top_bar, text="From:").pack(side="left", padx=(18, 6), pady=10)
        saved_lang = self._get_saved("language")
        self.lang_var = ctk.StringVar(
            value=saved_lang if saved_lang in config.LANGUAGES else "Spanish")
        self.lang_menu = ctk.CTkOptionMenu(
            top_bar, variable=self.lang_var, values=list(config.LANGUAGES.keys()),
            width=130, command=self._on_language_change)
        self.lang_menu.pack(side="left", padx=6, pady=10)
        ctk.CTkLabel(top_bar, text="➜  English",
                     font=ctk.CTkFont(weight="bold")).pack(side="left", padx=(6, 0))

        self.start_button = ctk.CTkButton(
            top_bar, text="▶  Start", width=120, command=self.toggle_translation,
            fg_color="#1f8b4c", hover_color="#166437")
        self.start_button.pack(side="right", padx=12, pady=10)

        self.clear_button = ctk.CTkButton(
            top_bar, text="🗑  Clear", width=90, command=self.clear_text,
            fg_color="#3a3a3a", hover_color="#2a2a2a")
        self.clear_button.pack(side="right", padx=(12, 0), pady=10)

        # ----------------------- Share URL row -----------------------------
        ctk.CTkLabel(self, text=share_note, anchor="w",
                     text_color="#8ab4f8").pack(side="top", fill="x", padx=16)

        # -------------------- Mic level meter row --------------------------
        level_row = ctk.CTkFrame(self, fg_color="transparent")
        level_row.pack(side="top", fill="x", padx=16, pady=(4, 4))
        ctk.CTkLabel(level_row, text="Mic level:").pack(side="left", padx=(0, 8))
        self.level_bar = ctk.CTkProgressBar(level_row, height=12,
                                            progress_color="#2fa572")
        self.level_bar.pack(side="left", fill="x", expand=True)
        self.level_bar.set(0.0)

        # ------------------------- Status label ---------------------------
        self.status_var = ctk.StringVar(value="Idle. Select your Focusrite and press Start.")
        ctk.CTkLabel(self, textvariable=self.status_var, anchor="w",
                     text_color="#9a9a9a").pack(side="top", fill="x", padx=16)

        # ------------- Two text panes: transcript | translation ------------
        panes = ctk.CTkFrame(self, fg_color="transparent")
        panes.pack(side="top", fill="both", expand=True, padx=10, pady=(4, 10))
        panes.grid_columnconfigure((0, 1), weight=1, uniform="pane")
        panes.grid_rowconfigure(1, weight=1)

        self.input_label_var = ctk.StringVar(value=f"Input  ({self.lang_var.get()})")
        ctk.CTkLabel(panes, textvariable=self.input_label_var,
                     font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, sticky="w", padx=8, pady=(0, 2))
        ctk.CTkLabel(panes, text="Translation  (English)",
                     font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=1, sticky="w", padx=8, pady=(0, 2))

        # Explicit colors: some CustomTkinter versions render textbox default
        # text nearly invisible in dark mode. Segoe UI exists only on Windows;
        # elsewhere CTk's platform default family is used.
        big_font = (ctk.CTkFont(family="Segoe UI", size=18)
                    if sys.platform == "win32" else ctk.CTkFont(size=18))
        box_style = dict(wrap="word", corner_radius=10, font=big_font,
                         text_color="#f5f5f5", fg_color="#1d1d1d")
        self.input_box = ctk.CTkTextbox(panes, **box_style)
        self.input_box.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
        self.input_box.configure(state="disabled")

        self.output_box = ctk.CTkTextbox(panes, **box_style)
        self.output_box.grid(row=1, column=1, sticky="nsew", padx=(5, 0))
        self.output_box.configure(state="disabled")

        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self._start_monitor()

    # ------------------------------------------------------------------ #
    #  UI helpers (thread-safe: marshal onto the Tk main thread)         #
    # ------------------------------------------------------------------ #
    def _get_saved(self, key):
        try:
            return self.store.get_setting(key) if self.store else None
        except Exception:
            return None

    def _save_setting(self, key, value):
        if self.store is not None:
            self.store.set_setting(key, value)

    def _set_status(self, message):
        self.after(0, lambda: self.status_var.set(message))

    def _worker_status(self, message):
        # Any worker signal (loading, download progress, ready line) counts
        # as liveness for the watchdog (D16).
        self._last_alive = time.time()
        self._set_status(message)

    def _append_to(self, box, text):
        def _do():
            box.configure(state="normal")
            box.insert("end", text + " ")
            box.see("end")
            box.configure(state="disabled")
        self.after(0, _do)

    def _on_level(self, level):
        if self._level_pending:
            return  # an update is already queued; don't flood Tk
        self._level_pending = True

        if level >= config.SILENCE_PEAK:
            self._last_voice = time.time()  # watchdog: mic is hearing speech

        def _do():
            self._level_pending = False
            self.level_bar.set(level)
            self.level_bar.configure(
                progress_color="#c0392b" if level > 0.95 else "#2fa572")
        self.after(0, _do)

    # ------------------------------------------------------------------ #
    #  Idle mic monitor (runs while NOT translating)                     #
    # ------------------------------------------------------------------ #
    def _start_monitor(self):
        if not self.input_devices:
            return
        self.monitor_stop_event = threading.Event()
        self.monitor = audio.InputStream(
            device_index=self.input_devices[self.device_var.get()],
            stop_event=self.monitor_stop_event,
            on_level=self._on_level,
            on_error=lambda e: self._set_status(f"Monitor: cannot open device ({e})"))
        self.monitor.start()

    def _stop_monitor(self):
        self.monitor_stop_event.set()
        if self.monitor is not None and self.monitor.is_alive():
            self.monitor.join(timeout=2.0)
        self.monitor = None

    def _on_device_change(self, choice):
        self._save_setting("device_label", choice)
        if not self.running:
            self._stop_monitor()
            self._start_monitor()

    def _on_language_change(self, choice):
        code = config.LANGUAGES[choice]
        self.input_label_var.set(f"Input  ({choice})")
        self._save_setting("language", choice)
        if (code is not None and code != "en"
                and code not in mt.available_sources()):
            self._set_status(
                f"Note: the installed translator can't handle {choice} — "
                "the translation pane will stay empty (transcript only).")

    def clear_text(self):
        """Operator action: wipe both panes, the server's in-memory history,
        and every connected phone's screen."""
        for box in (self.input_box, self.output_box):
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.configure(state="disabled")
        if self.server is not None:
            self.server.clear()
        self._set_status("Text cleared (desktop, history, and all phones).")

    # ------------------------------------------------------------------ #
    #  Start / Stop                                                      #
    # ------------------------------------------------------------------ #
    def toggle_translation(self):
        if self.running:
            self._stop_translation()
        else:
            self._start_translation()

    def _start_translation(self):
        if not self.input_devices:
            self._set_status("No input devices found — plug in the Focusrite and restart.")
            return

        self._stop_monitor()  # release the device for the recorder

        self.stop_event = threading.Event()
        self.audio_queue = queue.Queue()

        self.recorder = audio.InputStream(
            device_index=self.input_devices[self.device_var.get()],
            stop_event=self.stop_event,
            on_level=self._on_level,
            chunk_queue=self.audio_queue,
            on_error=self._on_audio_error)

        # Snapshot the language on the UI thread; workers must not touch Tk vars
        language = config.LANGUAGES[self.lang_var.get()]
        self.infer_worker = InferenceWorker(
            engine=self.engine,
            audio_queue=self.audio_queue,
            stop_event=self.stop_event,
            language=language,
            on_status=self._worker_status,
            on_result=self._on_result,
            on_fatal=self._on_inference_error)

        if self.store is not None:
            self.store.start_session(language)

        self.recorder.start()
        self.infer_worker.start()

        self.running = True
        self._last_alive = time.time()
        self._last_voice = 0.0
        self.after(15000, self._watchdog)
        self.start_button.configure(text="■  Stop", fg_color="#b03a3a",
                                    hover_color="#7d2929")
        self.device_menu.configure(state="disabled")
        self.lang_menu.configure(state="disabled")
        self._set_status("Listening…")

    def _watchdog(self):
        """Warn when the mic hears speech but the pipeline produces nothing
        (D16) — a silently wedged pipeline is the worst live failure mode."""
        if not self.running:
            return
        now = time.time()
        if (now - self._last_alive > config.WATCHDOG_SECONDS
                and now - self._last_voice < 30):
            self._set_status(
                "⚠ Mic is active but nothing has been transcribed for a "
                "while — the pipeline may be stuck. Try Stop, then Start.")
        self.after(15000, self._watchdog)

    def _stop_translation(self):
        self.stop_event.set()
        self.running = False
        if self.store is not None:
            self.store.end_session()
        self.start_button.configure(text="▶  Start", fg_color="#1f8b4c",
                                    hover_color="#166437")
        self.device_menu.configure(state="normal")
        self.lang_menu.configure(state="normal")
        self._set_status("Stopped.")
        # Hand the device back to the idle monitor after the recorder lets go
        self.after(500, lambda: self._start_monitor() if not self.running else None)

    # ------------------------------------------------------------------ #
    #  Worker callbacks (arrive on worker threads)                       #
    # ------------------------------------------------------------------ #
    def _on_result(self, text, translation, _lang):
        # text or translation may be None: translation is sentence-buffered,
        # so it can arrive with a later chunk or on its own at Stop (D14).
        self._last_alive = time.time()
        if self.store is not None:
            self.store.add_utterance(text, translation)
        if text:
            self._append_to(self.input_box, text)
            if self.server is not None:
                self.server.broadcast("input", text)
        if translation:
            self._append_to(self.output_box, translation)
            if self.server is not None:
                self.server.broadcast("translation", translation)

    def _on_audio_error(self, e):
        self._set_status(f"Audio error: {e}")
        self.after(0, self._stop_translation)

    def _on_inference_error(self, e):
        self._set_status(f"Inference error: {e}")
        self.after(0, self._stop_translation)

    # ------------------------------------------------------------------ #
    #  Clean shutdown on window close                                    #
    # ------------------------------------------------------------------ #
    def on_closing(self):
        try:
            self.stop_event.set()
            self.monitor_stop_event.set()
            for t in (self.recorder, self.infer_worker, self.monitor):
                if t is not None and t.is_alive():
                    t.join(timeout=2.0)
            if self.server is not None:
                self.server.stop()
            if self.store is not None:
                self.store.close()
        except Exception:
            pass  # never let cleanup errors block the window from closing
        finally:
            self.destroy()
