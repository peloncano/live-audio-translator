# Live Audio Translator

A Python desktop app that listens to a microphone and shows, side by side and in near real time:

- the **transcript** of what is being said (e.g. Spanish), and
- its **English translation**.

It also serves a **live web page** that people on the same Wi-Fi can open on their phones to follow along. Everything runs locally — on an NVIDIA GPU where available, otherwise on the CPU — nothing is sent to the cloud.

## Project layout

```
live-audio-translation/
├── main.py                  # entry point — run this
├── setup_translator.py      # one-time Opus-MT model conversion
├── requirements.txt
├── CLAUDE.md                # working instructions for AI coding assistants
├── models/                  # converted translation models (created by setup)
├── docs/
│   ├── architecture.md      # data flow, threads, web protocol, latency budget
│   ├── decisions.md         # every design decision + why (read before changing things)
│   ├── environment.md       # this machine's quirks (Python 3.12, Smart App Control…)
│   └── roadmap.md           # ideas discussed but not built
├── tests/
│   ├── test_segmentation.py # utterance segmentation (mocked PyAudio, lossless checks)
│   └── test_webserver.py    # pages, SSE, history, reconnect, clear
└── translator/
    ├── config.py            # all tunables + per-platform compatibility shims
    ├── audio.py             # device listing + microphone capture thread
    ├── backends.py          # Whisper backend adapters (CUDA / Apple Metal / CPU)
    ├── mt.py                # translation model adapters (Opus-MT / NLLB / MADLAD)
    ├── engine.py            # two-stage pipeline & worker thread
    ├── textflow.py          # sentence splitter for translation buffering
    ├── store.py             # SQLite archive: sermons + settings (data/, off hot path)
    ├── webserver.py         # phone-facing live page (stdlib HTTP + SSE)
    └── gui.py               # CustomTkinter window, wires everything together
```

## How it works

Two GPU stages, chained per spoken utterance:

```
Mic ─► [Recorder thread] ─► queue ─► [Inference thread] ──────────► GUI panes
       PyAudio, 16 kHz               Stage 1: Whisper large-v3-turbo   └─► Web server ─► phones
       pause-based utterance                  transcribes (CUDA fp16)      (SSE stream)
       segmentation                  Stage 2: Opus-MT es→en
                                              translates (CUDA fp16, ~50–150 ms)
```

The recorder doesn't cut audio on a fixed timer — it buffers while someone is speaking and cuts when it hears a ~0.9 s pause (10 s hard cap for monologues, plus a short pre-roll so word onsets aren't clipped). Whisper and Opus-MT therefore almost always receive **complete sentences**, which materially improves translation quality — Opus-MT translating half a Spanish clause guesses at gender and word order; given the full sentence it doesn't have to.

Two further accuracy mechanisms run on top of that (see D14 in `docs/decisions.md`):

- **Rolling context for Whisper** — each utterance is decoded with a prompt made of the last ~40 transcript words plus a configurable domain hint, so chunk N+1 knows what chunk N said and domain vocabulary stays consistent.
- **Sentence-buffered translation** — the transcript pane updates per utterance, but text only goes to the translation model once complete sentences are available; unfinished fragments wait for their ending (and are flushed on Stop). The translation pane therefore trails the transcript by up to one sentence — that's deliberate.

Why two stages? Whisper's `large-v3-turbo` is fast but was distilled **without** the translate task — asked to translate, it silently returns a transcript. So this app transcribes with turbo and hands the text to a small dedicated translation model (Helsinki-NLP Opus-MT es-en) running on the same CTranslate2 engine. That's faster than single-stage `large-v3` translation *and* produces both the original text and the translation.

## Sharing to phones

The app starts a web server on port `8765` automatically. The blue line under the top bar shows the exact address — e.g. `http://192.168.1.23:8765`. Anyone on the **same Wi-Fi network** can open:

| URL | Shows |
|---|---|
| `/` | transcript and translation interleaved |
| `/input` | original language only (e.g. Spanish) |
| `/translation` | English only |

The pages are dark-themed, phone-friendly, auto-scroll (pausing when the reader scrolls up), and keep the screen awake where the browser allows it. Viewers who join late start from the moment they loaded the page; a **"Show earlier text"** button pulls in everything from before they joined. Phones that briefly drop Wi-Fi resume exactly where they left off (no gaps, no duplicates).

**Storage & clearing:** the live web feed is served from memory (last 1,000 entries — roughly an hour of speech). Since D16, every session is **also archived locally** to `data/translator.db` (SQLite) so a crash or restart doesn't lose the sermon — nothing ever leaves the machine. The **🗑 Clear** button empties the live buffer, both desktop panes, and every connected phone's screen (the archive is unaffected) — clearing is deliberately operator-only, so an audience member can't erase it for everyone.

> **Windows Firewall:** the first time you press Start after launching, Windows may ask whether to allow Python to accept connections — choose **Allow** on *Private networks*, or phones won't be able to connect. The URL only works for devices on your local network; nothing is exposed to the internet.

## Requirements

| Component | Requirement |
|---|---|
| OS | Windows 11 (primary, tested live) · macOS · Linux |
| GPU | Uses the best path available per machine: NVIDIA GPU (CUDA fp16, ~2.5 GB VRAM) · Apple-Silicon Mac (Metal GPU via MLX) · anything else falls back to CPU int8, where a smaller Whisper model in `config.py` keeps up with live speech better. |
| Python | **3.12** on Windows (3.14 has no PyAudio wheel); 3.12+ elsewhere (PyAudio compiles against an installed PortAudio) |
| Microphone | Any input device PyAudio can see |

On Windows/Linux with an NVIDIA card, the CUDA runtime comes from the `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` pip packages — **no system CUDA Toolkit needed**. `translator/config.py` puts their libraries on the loader path at startup and picks the backend automatically: CUDA fp16 where an NVIDIA GPU exists, the Metal GPU (via `mlx-whisper`) on Apple-Silicon Macs, CPU int8 otherwise. `TRANSLATOR_DEVICE=cpu` forces the CPU path; `TRANSLATOR_WHISPER_BACKEND=ct2` forces faster-whisper on a Mac (for comparison).

## Setup

**Windows**, from the project folder:

```powershell
# 1. Create a virtual environment with Python 3.12
py -3.12 -m venv .venv

# 2. Runtime dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Converter dependencies (used once, by the next step)
.\.venv\Scripts\python.exe -m pip install torch transformers

# 4. One-time: download + convert a translation model. Recommended: nllb-600m
#    (markedly better than the original opus-mt; ~2.5 GB download → ~600 MB).
#    Options: opus-mt (default, lightweight, es-only) · nllb-600m · madlad-3b
.\.venv\Scripts\python.exe setup_translator.py nllb-600m
```

The app auto-selects the best installed translation model per machine (`TRANSLATOR_MODEL = "auto"`); compare candidates on your own material with `tests/bench_translation.py`. With NLLB or MADLAD installed, **every language in the From dropdown translates to English**, not just Spanish.

**macOS / Linux** — same steps, but PyAudio needs PortAudio installed first,
and the venv paths use `bin/` instead of `Scripts\`:

```bash
# 0. PortAudio (build dependency for PyAudio)
brew install portaudio                  # macOS (also: brew install python-tk if Tk is missing)
sudo apt install portaudio19-dev        # Debian/Ubuntu

# 1-4. as above, with the Unix interpreter path
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip install torch transformers
./.venv/bin/python setup_translator.py
```

On first run, macOS asks for **microphone permission** (grant it to the terminal or app you launch from) and for permission to **accept incoming connections** (needed for the phone page). On Linux, open the web port if a firewall is active: `sudo ufw allow 8765`.

The first app run also downloads the Whisper model (~1.6 GB) to the HuggingFace cache (`%USERPROFILE%\.cache\huggingface` on Windows, `~/.cache/huggingface` elsewhere).

## Usage

```powershell
.\.venv\Scripts\python.exe main.py    # Windows
```

```bash
./.venv/bin/python main.py            # macOS / Linux
```

1. Pick your microphone / audio interface in the **Input Device** dropdown — the **Mic level** bar should move when you speak; if it doesn't, try another entry for the same hardware.
2. Pick the spoken language in the **From** dropdown (defaults to Spanish).
3. Share the URL shown in blue with your audience (same Wi-Fi).
4. Click **▶ Start**. The first start takes a few seconds while both models load into VRAM.
5. Speak — the transcript appears on the left, English on the right, and both stream to connected phones, roughly 3–4 seconds behind speech.

The status bar proves where inference runs after loading: `Device: NVIDIA GeForce RTX 2080 Ti | Whisper large-v3-turbo + Opus-MT on cuda (float16)` — or `Device: CPU (…) | … on cpu (int8)` on machines without CUDA. You can double-check with `nvidia-smi` or Task Manager → GPU.

### Expected latency

Transcript text appears roughly 1–2 s after the speaker **pauses** (0.9 s pause detection + inference) — short remarks show up almost immediately, and only an unbroken monologue waits for the 10 s cap. The translation trails the transcript by up to one sentence (it waits for sentence-final punctuation — accuracy over speed). This is both faster and more accurate than fixed-interval chunking, because sentences are never sliced mid-word.

### Accuracy tips

- **Microphone quality dominates.** A Bluetooth headset mic (call-oriented profile, aggressive noise suppression) audibly hurts recognition — prefer a USB/wired mic or an audio interface.
- If a domain word keeps being misheard, put it (or a short phrase using it) in `DOMAIN_PROMPTS` in `translator/config.py`.
- If sentences still get chopped, raise `PAUSE_SECONDS`; if the output feels sluggish in back-and-forth conversation, lower it.

## Configuration

Everything tunable lives in [`translator/config.py`](translator/config.py):

| Constant | Default | Notes |
|---|---|---|
| `PAUSE_SECONDS` | `0.9` | Silence gap that ends an utterance. 0.9 suits sermon-style delivery (dramatic mid-sentence pauses); lower toward ~0.5 for snappy conversational turns. |
| `MAX_UTTERANCE_SECONDS` | `10` | Cap for unbroken speech. The cut lands at the quietest moment in the last `CAP_SPLIT_WINDOW` (2 s) and the audio after the cut carries into the next utterance — nothing is dropped. |
| `PRE_ROLL_SECONDS` | `0.3` | Audio kept from before speech onset so first syllables aren't clipped |
| `MIN_VOICED_SECONDS` | `0.3` | Sounds shorter than this (door slams, coughs) are discarded |
| `WEB_PORT` | `8765` | Port for the phone-facing web page |
| `MODEL_NAME` | `"large-v3-turbo"` | Whisper model for transcription |
| `COMPUTE_TYPE` | `"float16"` | `"int8_float16"` halves VRAM |
| `SILENCE_PEAK` | `0.010` | Chunks quieter than this skip inference entirely |
| `TRANSLATOR_MODEL` | `"auto"` | Stage-2 model: `auto` picks the best installed (MADLAD on CUDA, NLLB on CPU/Apple, Opus-MT fallback). Force with the `TRANSLATOR_MT` env var. Translatable languages come from the selected model (Opus-MT: Spanish only; NLLB/MADLAD: all listed languages). |
| `DOMAIN_PROMPTS` | es: church seed | Per-language hint fed to Whisper (with a rolling transcript tail) so domain words are heard right — *cuervos*, not *cuerpos*. Tuned for sermons; edit or empty it for other domains. |
| `CONTEXT_WORDS` | `40` | How many previous transcript words Whisper sees per utterance. |
| `MAX_PENDING_CHARS` | `300` | Translation waits for complete sentences; an unfinished fragment is flushed anyway past this size (and on Stop). |

Languages without an entry in `TRANSLATABLE` still get a live transcript; the translation pane stays empty and the status bar says so.

## Windows-specific notes

### Smart App Control and PyAV

`faster-whisper` imports PyAV (`av`), which bundles **unsigned FFmpeg DLLs**. With Windows **Smart App Control** enabled, that import fails (`An Application Control policy has blocked this file`). This app never decodes audio files — it feeds raw numpy arrays — so `translator/config.py` registers a stub `av` module when the real one is blocked. **No security settings need to be changed.**

### Why Python 3.12?

PyAudio publishes prebuilt Windows wheels only up to Python 3.12/3.13. On newer Pythons, pip tries to compile it from source, which needs MSVC Build Tools + PortAudio and fails on most machines.

## Troubleshooting

- **Phones can't reach the URL** — phone not on the same Wi-Fi, or Windows Firewall blocked Python (see the firewall note above). Test on the PC itself first: `http://localhost:8765`.
- **`Web sharing disabled — port 8765 unavailable`** — another app owns the port; change `WEB_PORT` in `translator/config.py`.
- **`Could not locate cudnn64_9.dll`** — `nvidia-cudnn-cu12` missing, or you're not using the venv's Python. Use the full `.\.venv\Scripts\python.exe` path.
- **`Translator model missing — run setup_translator.py`** — step 4 of Setup hasn't been run; you're in transcript-only mode.
- **`Audio error: [Errno -9997] Invalid sample rate`** — shouldn't normally appear anymore: devices that refuse 16 kHz are captured at their native rate and resampled in software. If it does appear, the device rejected even its own advertised default rate — on Windows, pick the hardware's MME entry in the dropdown; elsewhere pick another entry for the same hardware.
- **Mic level bar never moves** — wrong device selected, or the input is in exclusive use by another app.
- **Text lags far behind speech** — check the status bar: if it says `on cpu (int8)` on a machine that has an NVIDIA GPU, CUDA failed to initialize (missing `nvidia-*-cu12` packages, or not using the venv's Python). On genuinely CPU-only machines, pick a smaller `MODEL_NAME` (e.g. `"small"`) in `translator/config.py`.
