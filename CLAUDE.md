# CLAUDE.md

## What this project is

Live Spanish→English speech translation, running fully locally on the user's
GPU (NVIDIA RTX 2080 Ti). A CustomTkinter desktop app captures a microphone
(Focusrite USB interface), transcribes with Whisper, translates with Opus-MT,
and serves a live web page that phones on the same Wi-Fi follow in real time.

**Primary use case: church services** — a preacher speaks Spanish; the
congregation follows the English translation on their phones. Design decisions
favor continuous, long-form speech (sermons) over short conversational turns.

## Non-negotiable environment facts

Read `docs/environment.md` for detail. The short version:

- **ALWAYS use the venv interpreter**: `.\.venv\Scripts\python.exe`.
  The system Python is 3.14, which CANNOT run this project (PyAudio has no
  3.14 wheel). The venv is Python 3.12.10.
  (Those facts describe the Windows production machine. On a macOS/Linux dev
  checkout the interpreter is `.venv/bin/python` — see README Setup — and
  the backend auto-resolves to CPU int8; see docs/cross-platform-plan.md.)
- **Windows Smart App Control is ON** on this machine. Never suggest
  disabling it (it cannot be re-enabled without reinstalling Windows).
  It blocks PyAV's unsigned DLLs — `translator/config.py` stubs `av` out;
  do not remove that shim and do not add code paths that decode audio files.
- **No system CUDA install.** cuBLAS/cuDNN come from pip wheels; the shim in
  `translator/config.py` puts them on the DLL path. `config.apply_platform_shims()`
  must run before `faster_whisper` is imported, and `config.resolve_backend()`
  right after it (engine.py does both — keep them, in that order).
- Whisper `large-v3-turbo` **cannot translate** (distilled without the
  translate task). That's why translation is a separate Opus-MT stage. Don't
  "simplify" back to `task="translate"`.

## Commands

```powershell
# Run the app
.\.venv\Scripts\python.exe main.py

# Run tests (plain-assert scripts; they print ALL ... TESTS PASSED)
.\.venv\Scripts\python.exe tests\test_segmentation.py
.\.venv\Scripts\python.exe tests\test_webserver.py
.\.venv\Scripts\python.exe tests\test_textflow.py
.\.venv\Scripts\python.exe tests\test_store.py

# One-time model conversion (only if models/ is missing)
.\.venv\Scripts\python.exe setup_translator.py            # opus-mt (default)
.\.venv\Scripts\python.exe setup_translator.py nllb-600m  # recommended upgrade
```

There is no linter/formatter configured. Match the existing style: ~90 char
lines, section-divider comments, docstrings explaining *why*.

## Code map

| Path | Contents |
|---|---|
| `main.py` | Entry point (thin) |
| `translator/config.py` | ALL tunables + per-platform shims (DLL paths, av stub, CUDA .so preload) |
| `translator/audio.py` | Device listing; `InputStream` thread = mic capture + pause-based utterance segmentation |
| `translator/backends.py` | Whisper backend adapters (CT2 cuda/cpu, MLX Metal) — engine picks the best per machine |
| `translator/engine.py` | `TranslationEngine` (Whisper via backend adapter + Opus-MT) + `InferenceWorker` thread (owns rolling context + sentence buffering, D14) |
| `translator/textflow.py` | Sentence splitter for translation buffering (dependency-light, CI-tested) |
| `translator/mt.py` | Stage-2 translation adapters (Opus-MT / NLLB / MADLAD) — auto-picked per machine, D15 |
| `translator/store.py` | SQLite archive (sessions/utterances/settings), writer thread off the hot path, D16 |
| `translator/webserver.py` | Phone-facing live page: stdlib HTTP + SSE, event ids, `/history`, operator `clear()` |
| `translator/gui.py` | CustomTkinter window; wires audio → engine → panes + web server |
| `setup_translator.py` | Converts Helsinki-NLP/opus-mt-es-en to CTranslate2 into `models/` |
| `docs/` | Architecture, decision log (with rationale), environment specifics |
| `tests/` | Segmentation unit tests (mocked PyAudio) + web server functional tests |

## Hard rules when editing

1. **Tk is single-threaded.** Worker threads must never touch widgets or
   `StringVar`s. All UI updates go through `self.after(0, ...)`. Language/device
   selections are snapshotted on the UI thread before workers start.
2. **PyAudio streams must close in `finally`** blocks. The idle level monitor
   and the recorder share one device — always `_stop_monitor()` before
   starting the recorder and hand back after stopping (see gui.py).
3. **Never lose audio.** The segmenter's cap-split carries remainder audio
   into the next utterance; Stop flushes the tail. Any segmentation change
   must keep `tests/test_segmentation.py` (lossless assertions) passing.
4. **The web server stays stdlib-only** (no flask/websockets deps) and
   LAN-only. Clearing history is operator-only (desktop button) — never add
   a clear control to the web page.
5. Before changing architecture or "fixing" something that looks odd, check
   `docs/decisions.md` — most oddities are deliberate workarounds for this
   specific machine.

## Verification expectations

After touching `translator/audio.py` or `translator/webserver.py`, run their
test file. After any change, at minimum:
`.\.venv\Scripts\python.exe -c "import translator.gui, main"`.
GUI behavior can't be verified headlessly — say so rather than claiming it works.
