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
    ├── engine.py            # Whisper + Opus-MT GPU pipeline & worker thread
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

The recorder doesn't cut audio on a fixed timer — it buffers while someone is speaking and cuts when it hears a ~0.6 s pause (10 s hard cap for monologues, plus a short pre-roll so word onsets aren't clipped). Whisper and Opus-MT therefore almost always receive **complete sentences**, which materially improves translation quality — Opus-MT translating half a Spanish clause guesses at gender and word order; given the full sentence it doesn't have to.

Why two stages? Whisper's `large-v3-turbo` is fast but was distilled **without** the translate task — asked to translate, it silently returns a transcript. So this app transcribes with turbo and hands the text to a small dedicated translation model (Helsinki-NLP Opus-MT es-en) running on the same CTranslate2 engine. That's faster than single-stage `large-v3` translation *and* produces both the original text and the translation.

## Sharing to phones

The app starts a web server on port `8765` automatically. The blue line under the top bar shows the exact address — e.g. `http://192.168.1.23:8765`. Anyone on the **same Wi-Fi network** can open:

| URL | Shows |
|---|---|
| `/` | transcript and translation interleaved |
| `/input` | original language only (e.g. Spanish) |
| `/translation` | English only |

The pages are dark-themed, phone-friendly, auto-scroll (pausing when the reader scrolls up), and keep the screen awake where the browser allows it. Viewers who join late start from the moment they loaded the page; a **"Show earlier text"** button pulls in everything from before they joined. Phones that briefly drop Wi-Fi resume exactly where they left off (no gaps, no duplicates).

**Storage & clearing:** the transcript lives only in the app's memory (last 1,000 entries — roughly an hour of speech); nothing is written to disk, and it's gone when the app closes. The **🗑 Clear** button in the desktop app empties that buffer, both desktop panes, and every connected phone's screen — clearing is deliberately operator-only, so an audience member can't erase it for everyone.

> **Windows Firewall:** the first time you press Start after launching, Windows may ask whether to allow Python to accept connections — choose **Allow** on *Private networks*, or phones won't be able to connect. The URL only works for devices on your local network; nothing is exposed to the internet.

## Requirements

| Component | Requirement |
|---|---|
| OS | Windows 11 (primary, tested live) · macOS · Linux |
| GPU | NVIDIA GPU with ~2.5 GB free VRAM recommended. Without one (macOS, non-NVIDIA boxes) the app falls back to CPU int8 — it works, but inference lags well behind live speech until you pick a smaller Whisper model in `config.py`. |
| Python | **3.12** on Windows (3.14 has no PyAudio wheel); 3.12+ elsewhere (PyAudio compiles against an installed PortAudio) |
| Microphone | Any input device PyAudio can see |

On Windows/Linux with an NVIDIA card, the CUDA runtime comes from the `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` pip packages — **no system CUDA Toolkit needed**. `translator/config.py` puts their libraries on the loader path at startup and picks the backend (CUDA fp16 vs. CPU int8) automatically; `TRANSLATOR_DEVICE=cpu` forces the CPU path.

## Setup

**Windows**, from the project folder:

```powershell
# 1. Create a virtual environment with Python 3.12
py -3.12 -m venv .venv

# 2. Runtime dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Converter dependencies (used once, by the next step)
.\.venv\Scripts\python.exe -m pip install torch transformers

# 4. One-time: download + convert the Opus-MT es→en translation model
.\.venv\Scripts\python.exe setup_translator.py
```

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

Text appears about a second after the speaker **pauses** (0.6 s pause detection + ~0.5 s inference) — short remarks show up almost immediately, and only an unbroken monologue waits for the 10 s cap. This is both faster and more accurate than fixed-interval chunking, because sentences are never sliced mid-word.

## Configuration

Everything tunable lives in [`translator/config.py`](translator/config.py):

| Constant | Default | Notes |
|---|---|---|
| `PAUSE_SECONDS` | `0.6` | Silence gap that ends an utterance. Raise to ~0.8 if a slow speaker's sentences get split; lower to ~0.4 for snappier output. |
| `MAX_UTTERANCE_SECONDS` | `10` | Cap for unbroken speech. The cut lands at the quietest moment in the last `CAP_SPLIT_WINDOW` (2 s) and the audio after the cut carries into the next utterance — nothing is dropped. |
| `PRE_ROLL_SECONDS` | `0.3` | Audio kept from before speech onset so first syllables aren't clipped |
| `MIN_VOICED_SECONDS` | `0.3` | Sounds shorter than this (door slams, coughs) are discarded |
| `WEB_PORT` | `8765` | Port for the phone-facing web page |
| `MODEL_NAME` | `"large-v3-turbo"` | Whisper model for transcription |
| `COMPUTE_TYPE` | `"float16"` | `"int8_float16"` halves VRAM |
| `SILENCE_PEAK` | `0.010` | Chunks quieter than this skip inference entirely |
| `TRANSLATABLE` | `{"es": ...}` | Language code → converted Opus-MT model dir. To add French: copy `setup_translator.py` with model id `Helsinki-NLP/opus-mt-fr-en`, then add `"fr"` here. |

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
