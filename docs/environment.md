# Environment (this specific machine)

Facts a future session will otherwise rediscover the hard way. Verified
2026-08-02.

## Hardware / OS

- Windows 11 Pro (build 10.0.26200)
- NVIDIA RTX 2080 Ti, 11 GB VRAM — Turing: fp16 yes, bf16 NO (never use
  bfloat16 compute types), int8 yes
- Focusrite USB audio interface as the microphone
- **Windows Smart App Control: ON** (`HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy`
  → `VerifiedAndReputablePolicyState = 1`). Blocks unsigned DLLs — it blocked
  PyAV's FFmpeg; it tolerated ctranslate2, onnxruntime, torch, pyaudio.
  Do NOT suggest disabling it (irreversible without reinstalling Windows).
- Developer Mode off → HuggingFace cache prints a symlink warning and stores
  file copies; harmless.

## Python

- System/default (`py`): **3.14.6** — cannot run this project (PyAudio has no
  cp314 wheel; source build fails: no MSVC, no PortAudio).
- Project venv `.venv`: **Python 3.12.10**, installed user-scope via
  `winget install Python.Python.3.12`. Both coexist; `py -3.12` selects it.
- **Always invoke `.\.venv\Scripts\python.exe` explicitly.**

## CUDA / models

- No system CUDA Toolkit. Runtime DLLs come from pip: `nvidia-cublas-cu12`,
  `nvidia-cudnn-cu12` → `.venv\Lib\site-packages\nvidia\{cublas,cudnn}\bin`,
  wired up by `config.apply_platform_shims()` at import time (renamed from
  `apply_windows_shims` when cross-platform support landed; see D11).
- Whisper `large-v3-turbo` (~1.6 GB) cached at
  `%USERPROFILE%\.cache\huggingface\hub\models--mobiuslabsgmbh--faster-whisper-large-v3-turbo`.
- Opus-MT converted model lives in-repo at `models/opus-mt-es-en-ct2\`
  (git-ignored). Regenerate with `setup_translator.py` (needs
  `pip install torch transformers` — torch CPU wheel is fine).
- Measured: Opus-MT es→en on GPU ≈ 140 ms warm for a full sentence;
  `ctranslate2.get_cuda_device_count()` returns 1.

## Networking

- Web server binds 0.0.0.0:8765. Windows Firewall must allow Python inbound
  on Private networks (user gets the prompt on first run; cannot be
  pre-authorized from here without admin).
- LAN IP is discovered via a UDP connect trick (`webserver.lan_ip()`).

## Package notes

- customtkinter is **6.0.0** — its dark-mode textbox default text color is
  broken/near-invisible; explicit colors are set in gui.py (see D10).
- Audio devices: Windows exposes each physical device several times (MME /
  WASAPI / WDM-KS). The MME entries accept 16 kHz capture most reliably
  (Windows resamples); WASAPI entries may raise `[Errno -9997]`.
