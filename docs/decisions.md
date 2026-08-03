# Decision log

Chronological record of every significant decision, the problem it solved,
and what was rejected. Read this before "fixing" anything that looks odd —
most oddities are deliberate workarounds for this specific machine.

---

## D1. Python 3.12 venv instead of the system Python 3.14

**Problem:** PyAudio publishes no wheel for Python 3.14; pip fell back to a
source build that failed (no MSVC Build Tools, and the build would also have
needed PortAudio via vcpkg).

**Decision:** Installed Python 3.12.10 alongside 3.14 (user-scope, via
winget) and built `.venv` on it. Everything else (ctranslate2 4.8.1,
onnxruntime 1.28) had 3.14 wheels — PyAudio was the sole blocker.

**Rejected:** Installing MSVC Build Tools (~GBs, still needs PortAudio);
switching to `sounddevice` (user explicitly specified PyAudio).

## D2. Stub out PyAV instead of touching Smart App Control

**Problem:** Windows Smart App Control (ON on this machine, registry
`VerifiedAndReputablePolicyState = 1`) blocks PyAV's unsigned FFmpeg DLLs.
`faster_whisper` imports `av` unconditionally at package import, so the whole
import chain failed with `ImportError: DLL load failed ... An Application
Control policy has blocked this file`.

**Decision:** `translator/config.py` registers an empty stub module under
`sys.modules["av"]` when the real import fails. Safe because faster-whisper
only uses PyAV to decode audio *files*, and this app feeds raw numpy arrays.

**Rejected:** Disabling Smart App Control — it's a security downgrade AND
cannot be re-enabled without reinstalling Windows. Never suggest it.

**Consequence:** `decode_audio()` (file input) would raise if ever called.
Don't add file-decoding features without revisiting this.

## D3. CUDA runtime from pip wheels, not a system CUDA Toolkit

**Problem:** ctranslate2 needs cuBLAS/cuDNN DLLs; no CUDA Toolkit installed.

**Decision:** `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` pip packages, with
`os.add_dll_directory()` (and PATH prepend) applied in
`config.apply_windows_shims()` **before** faster_whisper is imported.
engine.py enforces this ordering — imports there are deliberately not
alphabetical; the shim call sits between `from . import config` and
`from faster_whisper import WhisperModel`.

## D4. Two-stage pipeline (turbo transcribe → Opus-MT translate)

**Problem:** The user's original spec asked Whisper `large-v3-turbo` to
translate. Turbo was distilled **without** the translate task — given
`task="translate"` it silently returns the source-language transcript. The
user saw Spanish in the output and long delays.

**Decision:** Stage 1: turbo *transcribes* Spanish (fast, and produces the
input-text pane the user wanted). Stage 2: Helsinki-NLP `opus-mt-es-en`,
converted to CTranslate2 (`setup_translator.py` → `models/opus-mt-es-en-ct2`),
translates the text on the same GPU in ~50–150 ms (measured 140 ms warm).

**Rejected:**
- `large-v3` with `task="translate"`: real translation but ~3–5× slower,
  and gives no source-language text for the input pane.
- Running Whisper twice (transcribe + translate): doubles GPU time.
- NLLB-600M for multilingual coverage: heavier, and the use case is es→en.

**Consequence:** other input languages currently get transcript-only unless
an Opus-MT model for that pair is converted and added to
`config.TRANSLATABLE` (the mechanism exists; see README Configuration).

## D5. SentencePiece directly at runtime (no transformers/torch dependency)

**Decision:** The app tokenizes with the `source.spm`/`target.spm` files
(copied into the model dir by setup_translator.py) via the `sentencepiece`
package, then calls `ctranslate2.Translator` directly. `torch` and
`transformers` are needed only by the one-time conversion script.

**Why:** keeps runtime imports light, and avoids betting the app on whether
Smart App Control tolerates torch's DLLs (it did, but no reason to depend on it).

## D6. Fixed input language (Spanish) as default, not auto-detect

**Why:** on short utterances Whisper's per-chunk language detection is slow
and error-prone. Passing `language="es"` skips detection. Auto-detect remains
an option; detected language is surfaced in the status bar. Output side is a
fixed "➜ English" label because Whisper/Opus-MT here only target English.

## D7. Pause-based utterance segmentation (replaced fixed 3 s / 4 s chunks)

**Problem (evolved over three user reports):**
1. Fixed 4 s chunks → high latency and sentence fragments.
2. User asked what chunk size gives more translation context — answer:
   the real fix is cutting at pauses, not bigger timers.
3. With a preacher's continuous delivery, words were being **lost**.

**Decision (translator/audio.py `InputStream`):** buffer while speech is
present (peak ≥ `SILENCE_PEAK`); cut when silence lasts `PAUSE_SECONDS`
(0.6 s); 0.3 s pre-roll so word onsets survive; discard non-speech blips;
flush the tail on Stop.

**Word-loss fixes (the preacher case):**
- At the `MAX_UTTERANCE_SECONDS` (10 s) cap, don't cut blindly: cut at the
  **quietest buffer** in the trailing `CAP_SPLIT_WINDOW` (2 s) and **carry
  the remainder into the next utterance**. Zero bytes of speech are dropped —
  enforced by lossless assertions in `tests/test_segmentation.py`.
- Whisper's internal `vad_filter` turned **off**: redundant once the recorder
  segments by voice activity, and it clipped quiet first/last words.
  Hallucination protection is preserved because silence never reaches Whisper.

**Known limitation:** the peak threshold is crude. If the room is noisy the
floor can read as continuous speech (everything arrives in 10 s blocks →
raise `SILENCE_PEAK`); a near-whisper can read as silence (utterances end
early → lower it / raise mic gain). A future upgrade is streaming Silero VAD.

## D8. Web sharing via stdlib HTTP + Server-Sent Events

**Problem:** user wants the congregation to follow on phones (same Wi-Fi),
with independent input/translation views.

**Decision:** `translator/webserver.py` uses only the standard library
(ThreadingHTTPServer + SSE). Routes: `/` (both, interleaved), `/input`,
`/translation`. HTML/CSS/JS is one embedded template. LAN-only, port 8765.

**Rejected:** Flask/FastAPI/websockets (dependency weight for a page this
small); any internet exposure (privacy + this is a live mic feed).

**Details that matter:**
- SSE chosen over websockets: one-directional data fits, and EventSource
  gives automatic reconnection for free.
- Phone pages: auto-scroll that pauses when the reader scrolls up; screen
  wake-lock where supported.
- Windows Firewall must allow Python on private networks or phones can't
  connect (documented in README; cannot be automated without admin).

## D9. Join-from-now, on-demand history, operator-only clear

**Problem:** originally every new viewer got the full session replayed;
user asked that viewers start at join time, with full history still
available, plus a way to clear the buffer.

**Decision:**
- Every event gets an incrementing **id**. Fresh SSE connects (no
  `Last-Event-ID` header) receive nothing old; browser auto-reconnects send
  `Last-Event-ID` and get exactly the missed events (no gaps/duplicates).
- **"Show earlier text"** button fetches `/history` and prepends events with
  id < first-live-id (client-side filter prevents duplication).
- **Clear is a desktop-app button only** (`server.clear()`: empties history,
  broadcasts a `{"kind":"clear"}` event that wipes phone screens). Deliberately
  NOT on the web page — any audience member could otherwise erase the feed
  for everyone. Ids are not reset on clear, keeping reconnect logic valid.
- Storage is **in-memory only** (last `MAX_HISTORY=1000` events, ~an hour of
  speech); nothing on disk; gone on app close. User knows; a save-transcript
  feature was floated as future work.

## D10. GUI details that look arbitrary but aren't

- **Explicit textbox colors** (`text_color="#f5f5f5"`, `fg_color="#1d1d1d"`):
  CustomTkinter 6.0.0 rendered default dark-mode textbox text nearly
  invisible ("text is barely showing" bug report).
- **Idle mic level monitor**: a second `InputStream` (levels only) runs while
  stopped so the user can verify the right Focusrite entry before starting.
  It must be stopped before the recorder opens the same device, and is
  restarted 500 ms after Stop (device release race).
- **Meter updates are coalesced** (`_level_pending` flag) so ~16 Hz audio
  callbacks don't flood the Tk event queue.
- **Red meter above 0.95 peak** = clipping warning (clipped audio hurts ASR).
- **GPU name in the status bar** (via `nvidia-smi`) exists because the user
  explicitly asked for proof that inference runs on the GPU.

## D11. Runtime backend detection instead of hardcoded CUDA (cross-platform Phase 1)

**Problem:** `DEVICE = "cuda"` / `COMPUTE_TYPE = "float16"` were constants —
fatal on macOS (no CUDA; CTranslate2 has no Metal backend) and on
non-NVIDIA Linux. Roadmap item 6 asks for macOS/Linux support
(full plan: docs/cross-platform-plan.md).

**Decision:**
- `config.resolve_backend()` picks the backend at engine import:
  `ctranslate2.get_cuda_device_count() > 0` → `("cuda", "float16")`, else
  `("cpu", "int8")`. `TRANSLATOR_DEVICE=cpu|cuda` overrides. It must run
  **after** the shims (CUDA libs must be loadable when ctranslate2 probes),
  which is why engine.py calls the two back-to-back before importing
  faster_whisper.
- `apply_windows_shims()` renamed to `apply_platform_shims()`; the Windows
  branch is unchanged (D2/D3 still apply verbatim). A new Linux branch
  preloads the nvidia pip wheels' `.so`s via `ctypes.CDLL(..., RTLD_GLOBAL)`
  — the `.so` analog of D3, needed because `LD_LIBRARY_PATH` can't be
  changed after process start. macOS: no shim.
- `engine.gpu_name()` → `device_name()`: returns the CPU architecture when
  not on CUDA, keeping the status bar honest (the D10 "proof" requirement).

**Rejected:** bfloat16 anywhere (Turing has no bf16 — environment.md);
resolving the backend lazily inside `load()` (the GUI title and status line
read `config.DEVICE` and would show `None` before first Start).

**Consequence:** `config.DEVICE`/`COMPUTE_TYPE` are `None` until
`translator.engine` is imported. Anything reading them must import engine
first (gui.py does, transitively). CPU int8 with `large-v3-turbo` is slow
(seconds per utterance) — acceptable fallback, but real CPU use wants a
smaller Whisper model (roadmap item 2).

## D12. Native-rate capture fallback + streaming resampler (cross-platform Phase 2)

**Problem:** `InputStream` opened the device hard-coded at 16 kHz. Windows
MME resamples in the OS, so this always worked on the primary machine —
but CoreAudio (macOS) and many ALSA devices only open at native rates and
raise `[Errno -9997] Invalid sample rate`.

**Decision (translator/audio.py):**
- `_open_stream()` tries 16 kHz first — try/except on the actual `pa.open`,
  so the Windows path is byte-for-byte what it was. On failure it reopens at
  the device's `defaultSampleRate`, with the read size scaled
  (`round(1024 * native/16000)`) so buffers keep the ~64 ms cadence the
  segmenter's buffers-per-second math assumes.
- A streaming `LinearResampler` (hand-rolled numpy linear interpolation)
  converts each buffer to 16 kHz **before** segmentation — the segmenter,
  the lossless tests, and Whisper all still see 16 kHz. It carries the last
  source sample and a fractional position across calls: no seams at buffer
  boundaries, total output within one sample of the exact rate ratio
  (locked in by test 7 at 48 kHz and the non-integer 44.1 kHz ratio).
- `list_input_devices()` surfaces `pulse`/`default` first on Linux (the GUI
  defaults to the first entry; ALSA lists dozens of aliases).

**Rejected:**
- `pa.is_format_supported()` probing: backends misreport; the open itself
  is ground truth.
- scipy `resample_poly`: a whole dependency for one function; linear
  interpolation without an anti-alias filter is acceptable for speech→ASR
  (revisit if transcription quality on native-rate devices looks degraded).
- Feeding native-rate audio straight to Whisper: faster-whisper expects
  16 kHz arrays, and every segmentation constant is in 16 kHz terms.

**Consequence:** monitor mode also resamples (levels are computed on the
16 kHz data — same peaks). A resampled buffer is occasionally empty
(`b""`) when the resampler is starved; the segmenter treats it as a silent
buffer, which is harmless.

## D13. Per-platform Whisper backend (MLX on Apple Silicon)

**Problem:** after D11, Apple-Silicon Macs ran Whisper on CPU int8 — the
M-series GPU sat idle because CTranslate2 has no Metal backend. The user's
requirement: the app must use the best available resources on whatever
machine it's installed on, with no architecture-based limitations.

**Decision:** stage 1 (Whisper) goes through an adapter layer,
`translator/backends.py`, with two implementations sharing one surface
(`load(on_status)` / `transcribe(audio_f32_16k, language) → (text, lang)`):
- `CT2Whisper` — faster-whisper/CTranslate2; CUDA fp16 or CPU int8. The
  primary Windows machine's path, behavior identical to before D13.
- `MLXWhisper` — mlx-whisper on the Metal GPU (`mlx-community/
  whisper-large-v3-turbo`, same model as `MODEL_NAME`). Model load is
  warmed in `load()` (mlx_whisper loads lazily per repo on first call).

`config.resolve_backend()` picks: CUDA → ct2/cuda; Apple Silicon with
mlx_whisper installed → mlx (CT2 stages stay cpu/int8); else ct2/cpu.
`TRANSLATOR_WHISPER_BACKEND=ct2` forces faster-whisper on a Mac for A/B
comparison. Stage 2 (Opus-MT) stays CTranslate2 everywhere — ~50–150 ms
even on CPU; a Metal path for it would buy nothing perceptible.

**Rejected:**
- whisper.cpp/pywhispercpp: also Metal, but a clunkier Python story than
  MLX and a second non-pip build dependency.
- Porting Opus-MT to MLX: cost (a custom conversion + decode loop) with no
  user-visible latency win.
- Making the backend a GUI choice now: it's auto-detected; a manual picker
  belongs to roadmap item 2 (selectable models) if ever.

**Consequences:**
- `vad_filter=False` was a faster-whisper argument; mlx-whisper has no VAD
  to disable — hallucination protection still holds because the recorder's
  segmentation never sends silence to the model (D7).
- `mlx-whisper` is a requirements.txt entry gated on
  `sys_platform == "darwin" and platform_machine == "arm64"`.
- MLX weights are a separate ~1.6 GB HF download
  (`mlx-community/whisper-large-v3-turbo`), cached alongside the CT2 ones.

## D14. Accuracy: rolling Whisper context, sentence-buffered translation, 0.9 s pause

**Problem (live sermon test, 2026-08-02, Luke 12:24):** three compounding
error classes were visible in a real run:
1. Whisper misheard domain words as everyday homophones with no context per
   chunk: *cuervos*→"cuerpos", *siegan*→"ciegan", *Mirad las aves*→"Mire
   las artes", *ni granero*→"mi granero".
2. Utterances were cut at brief oratorical pauses mid-sentence (0.6 s), so
   Opus-MT translated subject-less fragments and guessed pronouns/register
   ("He did that.", "people are feeding **you**" for the birds).
3. Opus-MT translated idioms literally ("pajaritos cafecitos" → "little
   coffees") — a model limitation, deferred (see below).

**Decision (three changes):**
- **Rolling context prompt.** The worker feeds each utterance an
  `initial_prompt` = per-language domain seed (`config.DOMAIN_PROMPTS`,
  tuned for church services, user-editable) + the last `CONTEXT_WORDS` (40)
  words of transcript. Both backends accept it (faster-whisper and
  mlx-whisper both implement `initial_prompt`). Once a domain word is
  transcribed correctly it stays consistent in later chunks.
  Hallucination risk from prompting is contained because the recorder
  never sends silence to Whisper (D7).
- **Sentence-buffered translation.** `translator/textflow.py::split_sentences`
  holds transcript back until sentence-final punctuation arrives; only
  complete sentences go to Opus-MT. The transcript pane stays per-utterance
  (instant); the translation pane trails by up to a sentence. Fragments are
  force-flushed past `MAX_PENDING_CHARS` (300) and on Stop, so nothing is
  ever silently dropped. GUI/webserver handle text-only and
  translation-only result events. Kept dependency-light and CI-tested
  (`tests/test_textflow.py`), incl. a guard so "Lucas 12.24" doesn't split.
- **`PAUSE_SECONDS` 0.6 → 0.9.** Preaching pauses mid-sentence longer than
  conversation; 0.6 s produced the fragment stream above. Costs ~0.3 s
  latency; buys whole sentences into both stages.

**Rejected / deferred:**
- Bigger beam sizes: kept beam 1 — context prompting attacks the actual
  error class (domain homophones); beam mostly costs latency here.
- Better translation model (NLLB-600M / MADLAD CT2): the right fix for
  literal idiom errors, but a model download/conversion step — deferred to
  roadmap item 2, not a quick tune.
- Time-based flush of the pending buffer: char-cap + Stop-flush is simpler
  and covers the realistic cases (continuous speech produces punctuation
  regularly).

**Consequence:** `TranslationEngine.process_chunk` became
`transcribe_chunk` (transcription only); translation orchestration lives in
`InferenceWorker`, which owns the context and pending buffers per session.
`on_result(text, translation, lang)` may now carry `None` for either field.

## D15. Stage-2 model adapters: NLLB / MADLAD upgrades over Opus-MT

**Problem:** Opus-MT es→en is small and literal — the D14 test showed idiom
misses ("pajaritos cafecitos" → "little coffees") and pronoun guessing that
no amount of prompting fixes. Phase A of docs/accuracy-reliability-plan.md.

**Decision (translator/mt.py, same pattern as backends.py):**
- Adapters `OpusMT` / `NLLB` / `MADLAD` behind one surface
  (`load`, `translate(text, src_lang)`, `sources`, `name`). The engine holds
  whichever `mt.resolve_model()` picks.
- `config.TRANSLATOR_MODEL = "auto"` prefers quality within the machine's
  latency budget: CUDA → madlad-3b > nllb-600m > opus-mt; CPU/Apple → 
  nllb-600m > opus-mt > madlad-3b (3B on CPU unproven for live use).
  `TRANSLATOR_MT` env var forces a specific installed model.
- `setup_translator.py [opus-mt|nllb-600m|madlad-3b]` converts any of the
  three (int8 — ctranslate2 re-quantizes to the runtime compute type).
  NLLB needs FLORES language tokens + `eng_Latn` target prefix; MADLAD is
  T5-style with a `<2en>` source prefix; both use one `tokenizer.spm`.
- `tests/bench_translation.py` (manual, not CI) runs every installed model
  over the D14 failure sentences + optional private ones, side by side
  with latency. Private sermon sentences stay untracked
  (`bench_sentences*.txt` is git-ignored).
- **NLLB/MADLAD are multilingual (many→en)** — the static
  `config.TRANSLATABLE` dict is gone; translatability now comes from the
  selected adapter's `sources` (`engine.can_translate` /
  `mt.available_sources()`). With NLLB installed, every language in the
  From dropdown translates, not just Spanish.

**Rejected:** re-quantizing existing opus-mt installs (they keep working
as-is); GUI model picker (auto + env override suffices until roadmap
item 2's settings UI); LLM-translator (Phase B — only if NLLB/MADLAD still
miss on real sermons).

**Measured (M4, CPU int8, D14 eval set):** see the PR/bench output —
NLLB-600M fixed the "little coffees"-class errors at ~2× Opus-MT latency
(still well under the utterance budget).

## D16. Reliability: download progress/stall detection, worker retry, watchdog, SQLite archive

**Problem:** observed failure modes — the app once hung silently on a
0-byte model download ("Loading…" forever); a fatal engine error killed
the session with no recovery; a wedged pipeline would be invisible during
a live service; and a crash lost the whole sermon (in-memory only).
Phase D of docs/accuracy-reliability-plan.md.

**Decision:**
- **`backends.download_with_progress()`**: models are pre-downloaded with
  byte progress on the status bar (polling the HF cache folder — works
  regardless of which library downloads) and a stall detector
  (`DOWNLOAD_STALL_SECONDS` = 90 without new bytes → actionable error;
  the next Start resumes from the cached bytes).
- **Worker auto-recovery**: `InferenceWorker.run` gives the session ONE
  automatic retry — on a fatal error it announces, `engine.reset()`s
  (drops both models), reloads, and continues; a second failure surfaces
  via `on_fatal` as before.
- **Watchdog (gui)**: any worker signal counts as liveness; if the mic has
  heard speech recently but the worker has been silent for
  `WATCHDOG_SECONDS` (180), the status bar warns the operator. No
  auto-restart — the operator decides during a service.
- **SQLite archive (`translator/store.py`)**: `sessions` / `utterances` /
  `settings` in WAL mode at `data/translator.db` (git-ignored). All writes
  go through a queue to a dedicated writer thread — the hot path only
  enqueues. Device and language selections persist and restore on launch.
  Store failures never propagate (worst case: no archive). CI-tested
  (`tests/test_store.py`). The web server's in-memory history stays the
  live buffer (D9); the DB is the archive.

**Rejected:** auto-restarting the pipeline from the watchdog (an operator
mid-service should decide, not a timer); aborting a stalled download
thread (daemon thread keeps downloading — a retry resumes further along);
per-utterance fsync (WAL + commit-per-job is durable enough for this).
