# Cross-platform plan (Windows / macOS / Linux)

Implements roadmap item 6. The architecture is already mostly portable —
the web server is stdlib-only, the threading model is pure Python, and the
segmentation logic is platform-neutral. The work clusters into two real
engineering problems (compute backend, mic sample rates) and a tail of
small mechanical fixes.

Status legend: [ ] not started · [~] in progress · [x] done

## Phase 1 — Compute backend selection  [x]

`config.py` hardcoded `DEVICE = "cuda"` / `COMPUTE_TYPE = "float16"` — fatal
on macOS (no CUDA; CTranslate2 has no Metal backend) and on non-NVIDIA Linux.

- [x] `config.resolve_backend()`: CUDA present → `("cuda", "float16")`,
      otherwise → `("cpu", "int8")`. Called from engine.py **after** the
      platform shims (the CUDA libraries must be on the loader path before
      ctranslate2 probes for devices). `TRANSLATOR_DEVICE=cpu|cuda` forces.
- [x] `apply_windows_shims()` → `apply_platform_shims()` with per-OS
      branches. Windows branch unchanged (D2/D3). New Linux branch preloads
      the CUDA `.so`s from the nvidia pip wheels via `ctypes` (the Linux
      analog of D3 — `LD_LIBRARY_PATH` can't be changed after process
      start). macOS: nothing to shim.
- [x] `engine.gpu_name()` → `device_name()`: reports the CPU honestly when
      on the CPU path (the status bar exists as proof of where inference
      runs — see D10).
- [x] Window title reflects the detected backend instead of hardcoding
      "CUDA fp16" (pulled forward from Phase 3).
- [x] requirements.txt platform markers — the `nvidia-*-cu12` wheels don't
      exist for macOS and would break `pip install -r` (pulled forward from
      Phase 3).

**CPU speed expectation:** `large-v3-turbo` on CPU int8 will likely take
several seconds per 10 s utterance — usable but noticeably behind the
speaker. The real fix is roadmap item 2 (selectable models — `small` or
`medium` on CPU). Until then, CPU users should expect degraded latency; the
status bar and window title make the active backend visible.

## Phase 2 — Audio capture portability  [x]

The stream opened at a fixed 16 kHz (`config.SAMPLE_RATE`). Windows MME
resamples for you; **CoreAudio and many ALSA devices refuse 16 kHz** and
raise `paInvalidSampleRate`. See D12.

- [x] `InputStream._open_stream()`: try 16 kHz first (try/except on the
      actual open — backends lie to `is_format_supported`; the Windows path
      is unchanged). On refusal, reopen at the device's `defaultSampleRate`
      with the read size scaled to keep the ~64 ms buffer cadence, and a
      streaming `LinearResampler` downsamples to 16 kHz **before** the
      segmenter — segmentation math and lossless tests stay at 16 kHz.
      Hand-rolled numpy linear-interp (no scipy, no PyAV — see D2); carries
      the last sample across buffers, so no seams and no time lost.
- [x] Device enumeration UX: on Linux, `pulse`/`default` entries are
      surfaced first in `list_input_devices()` (the GUI defaults to the
      first entry). macOS lists each device once; nothing needed.
- [x] `tests/test_segmentation.py` tests 7–8: resampler seamlessness +
      length conservation at 48 kHz and 44.1 kHz, and a mocked device that
      refuses 16 kHz (fallback path end-to-end, 16 kHz-sized output).

## Phase 3 — Small mechanical fixes  [x]

- [x] requirements.txt platform markers (done in Phase 1).
- [x] Window title reflects backend (done in Phase 1).
- [x] Font: "Segoe UI" kept on Windows (rendering unchanged there); other
      platforms use CTk's default family at the same size.
- [x] PyAV stub: already a try/except — on macOS/Linux the real `av`
      imports fine; nothing to do.
- [x] `CREATE_NO_WINDOW`: already `getattr`-guarded; nothing to do.

## Phase 4 — Setup & docs  [x]

- [x] Per-OS install docs in README Setup: macOS (`brew install portaudio`,
      Tk-enabled Python, mic-permission and firewall prompts) and Linux
      (`portaudio19-dev`, `ufw allow 8765`).
- [x] README/CLAUDE.md show both `.\.venv\Scripts\python.exe` and
      `.venv/bin/python` forms; troubleshooting updated for the CPU
      fallback and the now-handled `[Errno -9997]`.
- [x] GitHub Actions matrix (windows/macos/ubuntu) running both test files
      (`.github/workflows/tests.yml`) — inert until the repo is pushed to
      GitHub.

## Phase 5 — Best backend per architecture  [x]

User requirement (2026-08-02): no architecture-based limitations — use the
best inference path on whatever machine the app is installed on. Phase 1
gave Apple-Silicon Macs CPU int8; their Metal GPU sat idle because
CTranslate2 has no Metal backend. See D13.

- [x] `translator/backends.py`: Whisper backend adapters with one surface —
      `CT2Whisper` (faster-whisper; CUDA fp16 / CPU int8) and `MLXWhisper`
      (mlx-whisper on the Metal GPU). `TranslationEngine` holds whichever
      `config.resolve_backend()` chose; Opus-MT stays CTranslate2
      everywhere (~50–150 ms even on CPU).
- [x] Selection: CUDA → ct2/cuda/fp16 · Apple Silicon + mlx-whisper
      installed → mlx · else ct2/cpu/int8. Forced via
      `TRANSLATOR_WHISPER_BACKEND=ct2|mlx` (A/B testing on a Mac).
- [x] `mlx-whisper` requirements marker (darwin + arm64 only); status bar
      and window title report the chosen backend (`BACKEND_DESC`).

## Remaining / follow-ups

- Windows re-verification on the production machine (GUI can't be checked
  headlessly): `import translator.gui, main`, both test files, and a live
  run confirming the status bar still says cuda/float16.
- A real macOS/Linux GUI smoke test (Tk + CustomTkinter + real mic) — the
  logic is tested, the rendering is not.
- CPU-latency UX: pair with roadmap item 2 (selectable models) so
  CPU-only machines get a usable default instead of large-v3-turbo.

## Order and risk

Phases 1 and 2 are independent; Phase 1 first since without it the app
can't even load models off the Windows box. Riskiest unknowns: CPU
inference latency being unacceptable for the live use case (mitigated by
model selection later — roadmap item 2), and PyAudio/portaudio quirks per
distro. The development Mac serves as the macOS test bed; the primary
Windows machine (docs/environment.md) must re-verify after every phase —
GUI behavior can't be checked headlessly.
