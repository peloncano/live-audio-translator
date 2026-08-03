# Roadmap

## Planned features (requested by the user, 2026-08-02)

Priority/order not yet decided. Notes are implementation guidance for a
future session, not commitments to a specific design.

### 1. Audio streaming of the translation (TTS)

Everything is text-based today; the app should also speak the English
translation with a predefined voice and stream that audio to listeners
(phones on the LAN, like the text pages — think earpiece-style live
interpretation).

- Needs a local TTS stage after Opus-MT in `engine.py` (candidates worth
  evaluating at build time: Piper, Kokoro — small, fast, run on this GPU or
  CPU; avoid cloud TTS, the project is deliberately fully local).
- Delivery: likely a `/listen` page streaming chunked audio; SSE won't carry
  audio — investigate MediaSource + fetch streaming or a simple HTTP audio
  stream per listener. Latency target: text and audio should stay roughly in
  sync (text already lands ~1–2 s after a pause).
- "Predefined voice" = configurable voice model, one voice for all listeners.

### 2. Selectable / better models (translation and, later, voices)

**Translation-model half landed 2026-08-02 (D15)** — stage-2 adapters
(Opus-MT / NLLB-600M / MADLAD-3B), auto-selection per machine, conversion
tooling, and an A/B benchmark; see docs/accuracy-reliability-plan.md
Phase A. Still open from this item: MADLAD benchmark, Whisper-size
selection UI, runtime model reload, and TTS voices.

Whisper model, Opus-MT model, and TTS voice are static constants in
`config.py` today.

- UI: a settings surface (dropdown or settings window) to pick the Whisper
  size, the translation model, and the TTS voice; persist the choice (see
  feature 5 — config storage).
- Requires making `TranslationEngine` reloadable at runtime (currently
  models load once and live for the app's lifetime; add an unload/reload
  path that frees VRAM between switches).
- Also evaluate newer/better translation models than opus-mt-es-en when this
  is picked up (quality was "decent" at build time; NLLB-distilled and
  MADLAD-400-3B-ct2 were known alternatives).

### 3. Connection counts for reporting

Record how many clients are connected to the website (and, once it exists,
the audio stream).

- The SSE client registry (`TranscriptServer._clients`) already knows the
  live viewer count — surface it in the desktop status bar and log it over
  time (join/leave events with timestamps) for after-service reporting.
- Distinguish text viewers by page (`/`, `/input`, `/translation`) and,
  later, audio listeners.

### 4. Metrics via OpenTelemetry

Instrument the pipeline with OTel: utterance count/duration, stage latencies
(Whisper, Opus-MT, TTS), queue depth, dropped/split utterances, connected
clients, GPU memory. Export locally (console/OTLP to a local collector) —
keep the no-cloud posture unless the user says otherwise. Keep
instrumentation OFF the hot path (the translation loop must not block on
metric export; use the SDK's batch processors).

### 5. Persist sermons + app configuration in SQLite

**Core landed 2026-08-02 (D16)** — `translator/store.py`: sessions/
utterances/settings in WAL SQLite at `data/translator.db`, writer thread
off the hot path, device+language restore on launch. Still open:
export-to-text UI and richer settings coverage (models, thresholds).

Capture entire sermons into a local DB **without affecting live translation
latency**, and use the same DB to store configuration (selected device,
language, models, thresholds) so the app restores its state on launch.

- Write path must be off the hot path: a dedicated writer thread consuming a
  queue (same pattern as the audio pipeline); SQLite in WAL mode.
- Schema sketch: `sessions(id, started_at, ended_at, language)`,
  `utterances(session_id, ts, input_text, translation_text)`,
  `settings(key, value)`.
- This subsumes the earlier "save transcript to disk on Stop" idea; an
  export-to-text function can read from the DB.
- The in-memory web history (`MAX_HISTORY`) stays as-is; the DB is the
  archive, not the live buffer.

### 6. macOS and Linux support

**In progress — see docs/cross-platform-plan.md** (Phase 1, backend
detection, landed 2026-08-02 as D11). Windows-only assumptions to unwind:

- `config.apply_platform_shims()` handles per-OS setup (was
  `apply_windows_shims`) — done.
- PyAudio install differs (portaudio via brew/apt); document per-OS setup.
- CUDA is NVIDIA-only: macOS needs a CPU/Metal story (faster-whisper
  supports CPU; ctranslate2 has no Metal — expect int8 CPU on Mac).
- `nvidia-smi` GPU-name lookup, `CREATE_NO_WINDOW` flag, and the
  `Lib/site-packages` DLL paths in config.py are Windows-specific.
- Tk/CustomTkinter fonts ("Segoe UI") need per-OS fallbacks.

### 7. Installable artifact

One-click install instead of the current venv + setup script ritual.

- Candidates: PyInstaller/Nuitka bundle + Inno Setup installer (Windows),
  later .dmg/.deb per feature 6.
- Hard parts to plan for: bundling CUDA DLLs (large), model downloads on
  first run (installer should NOT ship 2 GB of models — download with a
  progress UI), and Smart App Control on end-user machines (an unsigned
  installer/exe will be blocked — code signing likely required; see
  docs/environment.md on SAC).

## Earlier ideas (still relevant, lower priority)

- **Streaming Silero VAD** to replace the peak-threshold speech detector in
  `InputStream` (see D7's known limitation — noisy rooms / whisper-quiet
  speech). faster-whisper bundles a Silero ONNX model.
- **Sub-pause latency** via streaming partial transcription (re-transcribe a
  growing window and diff). Significant rework of engine.py — don't attempt
  casually.
- **QR code** in the desktop window for the share URL, so the congregation
  doesn't have to type an IP address.
