"""Constants and per-platform setup shims.

apply_platform_shims() MUST be called before importing faster_whisper
(engine.py does this) — it fixes machine-level issues:
  Windows: 1. Puts the pip-installed CUDA DLLs (cuBLAS/cuDNN) on the DLL
              search path.
           2. Stubs out PyAV if Smart App Control blocks its unsigned FFmpeg
              DLLs (faster_whisper only uses PyAV to decode audio FILES; this
              app feeds raw numpy arrays, so the stub is harmless).
  Linux:   Preloads the CUDA libraries from the nvidia pip wheels (the .so
           analog of the Windows DLL-path fix).
  macOS:   Nothing to shim (no CUDA; PyAV imports fine).

resolve_backend() then picks DEVICE/COMPUTE_TYPE for this machine — it must
run AFTER the shims so ctranslate2 can see the CUDA libraries when probing.
"""

import os
import sys
import types

# --------------------------- Models / inference ----------------------------
MODEL_NAME        = "large-v3-turbo"  # Whisper model (stage 1: transcription)
MLX_WHISPER_REPO  = "mlx-community/whisper-large-v3-turbo"  # same model, Metal weights

# Resolved per-machine by resolve_backend() below (engine.py calls it after
# apply_platform_shims()) — the goal is the best available inference path on
# whatever hardware the app is installed on:
#   NVIDIA GPU        → WHISPER_BACKEND "ct2", DEVICE cuda/float16 (never bf16
#                       — the primary machine's RTX 2080 Ti is Turing)
#   Apple Silicon     → WHISPER_BACKEND "mlx" (Metal GPU); CT2 stages on cpu/int8
#   everything else   → WHISPER_BACKEND "ct2", DEVICE cpu/int8
# DEVICE/COMPUTE_TYPE always describe the CTranslate2 stages (Opus-MT, and
# Whisper too when the backend is "ct2").
# Overrides: TRANSLATOR_DEVICE=cpu|cuda, TRANSLATOR_WHISPER_BACKEND=ct2|mlx.
WHISPER_BACKEND   = None              # "ct2" (faster-whisper) or "mlx" (Metal)
BACKEND_DESC      = None              # short human-readable summary for the UI
DEVICE            = None
COMPUTE_TYPE      = None
SAMPLE_RATE       = 16000             # Whisper's native sample rate
CHANNELS          = 1                 # mono
FRAMES_PER_BUFFER = 1024              # PyAudio read size (~64 ms; also VAD granularity)
SILENCE_PEAK      = 0.010             # below this peak a buffer counts as silence

# ---- Utterance segmentation (pause-based, replaces fixed-size chunks) ----
# Audio is buffered while someone speaks and cut when they pause, so Whisper
# and Opus-MT almost always receive complete sentences. Latency is now
# "pause + inference" (~1 s after the speaker stops) instead of a fixed timer.
PAUSE_SECONDS         = 0.9   # silence gap that ends an utterance (0.9: preachers
                              # pause mid-sentence; 0.6 cut clauses in half — D14)
MAX_UTTERANCE_SECONDS = 10    # soft cap — reached only during unbroken speech
CAP_SPLIT_WINDOW      = 2.0   # at the cap, cut at the quietest moment within
                              # this trailing window; the audio after the cut
                              # is carried into the next utterance (no loss)
PRE_ROLL_SECONDS      = 0.3   # audio kept before speech onset (word attacks)
MIN_VOICED_SECONDS    = 0.3   # discard blips with less voiced audio than this

# ---- Transcription context & translation buffering (accuracy — D14) ------
# Whisper decodes each utterance with an initial_prompt built from a rolling
# tail of the transcript plus an optional per-language domain seed, so chunk
# N+1 knows what chunk N said (fixes homophone drift: cuervos→cuerpos,
# siegan→ciegan, aves→artes). Seeds are tuned for the primary use case
# (church services); edit or empty them for other domains.
DOMAIN_PROMPTS = {
    "es": "Predicación cristiana evangélica; citas bíblicas Reina-Valera.",
}
CONTEXT_WORDS     = 40   # transcript words carried into the next prompt
# Translation is held back until whole sentences are available (Opus-MT
# mistranslates fragments); an unfinished remainder is flushed anyway once
# it grows past this, and on Stop.
MAX_PENDING_CHARS = 300

# ------------------------------- Web server --------------------------------
WEB_PORT = 8765                       # phones open http://<this-pc-ip>:8765

# ------------------------- Reliability (D16) --------------------------------
DOWNLOAD_STALL_SECONDS = 90   # model download with no bytes for this long → error
WATCHDOG_SECONDS       = 180  # mic active but no worker output for this long → warn

# -------------------------------- Paths ------------------------------------
PROJECT_ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH        = os.path.join(PROJECT_ROOT, "data", "translator.db")

# ------------------- Stage 2: translation model (D15) ----------------------
# Converted CTranslate2 model dirs (created by setup_translator.py).
# "auto" picks the best installed model for this machine — see mt.resolve_model();
# override with TRANSLATOR_MT=opus-mt|nllb-600m|madlad-3b.
TRANSLATOR_MODEL = "auto"
MT_MODEL_DIRS = {
    "opus-mt":   os.path.join(PROJECT_ROOT, "models", "opus-mt-es-en-ct2"),
    "nllb-600m": os.path.join(PROJECT_ROOT, "models", "nllb-200-600m-ct2"),
    "madlad-3b": os.path.join(PROJECT_ROOT, "models", "madlad400-3b-ct2"),
}
TRANSLATOR_DIR = MT_MODEL_DIRS["opus-mt"]  # legacy name, kept for docs/tools

# ------------------------------ Languages ----------------------------------
# Fixing the input language skips Whisper's per-chunk detection — faster and
# more accurate on short chunks than Auto-detect.
LANGUAGES = {
    "Auto-detect": None,
    "Spanish":     "es",
    "English":     "en",
    "Portuguese":  "pt",
    "French":      "fr",
    "German":      "de",
    "Italian":     "it",
    "Chinese":     "zh",
    "Japanese":    "ja",
    "Korean":      "ko",
    "Russian":     "ru",
    "Arabic":      "ar",
}
LANG_CODE_TO_NAME = {v: k for k, v in LANGUAGES.items() if v}

# Which languages stage 2 can translate depends on the selected model:
# Opus-MT is es-only; NLLB/MADLAD cover every language above. Ask
# mt.available_sources() — there is no static TRANSLATABLE list anymore (D15).


_shims_applied = False


def apply_platform_shims():
    """Idempotent per-OS fixes; must run before faster_whisper is imported."""
    global _shims_applied
    if _shims_applied:
        return
    _shims_applied = True

    if sys.platform == "win32":
        # 1) CUDA DLLs from the nvidia-* pip wheels
        nvidia_root = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia")
        for pkg in ("cublas", "cudnn"):
            bin_dir = os.path.join(nvidia_root, pkg, "bin")
            if os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

        # 2) PyAV stub when Smart App Control blocks the real import
        try:
            import av  # noqa: F401
        except Exception:
            stub = types.ModuleType("av")
            stub.__doc__ = "Stub: PyAV blocked by Smart App Control; file decoding unavailable."
            sys.modules["av"] = stub

    elif sys.platform.startswith("linux"):
        # ctranslate2 dlopens libcublas/libcudnn by soname at runtime, and
        # LD_LIBRARY_PATH can't be changed after process start — so preload
        # the pip-wheel copies instead: a library already loaded into the
        # process satisfies later dlopen calls. No-op when the nvidia wheels
        # aren't installed (CPU-only box).
        import ctypes
        import glob
        import sysconfig
        nvidia_root = os.path.join(sysconfig.get_paths()["purelib"], "nvidia")
        for pkg in ("cublas", "cudnn"):
            lib_dir = os.path.join(nvidia_root, pkg, "lib")
            for so in sorted(glob.glob(os.path.join(lib_dir, "*.so.*"))):
                try:
                    ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass  # optional sublibrary with unmet deps — skip

    # macOS: no CUDA and PyAV imports fine — nothing to shim.


def resolve_backend():
    """Pick the best inference path for this machine. Idempotent.

    Must run AFTER apply_platform_shims(): the CUDA libraries have to be on
    the loader path before ctranslate2 probes for devices. TRANSLATOR_DEVICE
    forces the CT2 device ("cpu", or "cuda" to fail loudly if CUDA is
    broken); TRANSLATOR_WHISPER_BACKEND=ct2 forces faster-whisper on an
    Apple-Silicon Mac (for comparing the two).
    """
    global WHISPER_BACKEND, BACKEND_DESC, DEVICE, COMPUTE_TYPE
    if WHISPER_BACKEND is not None:
        return

    import ctranslate2  # deferred: only safe to import once shims are applied

    forced_dev = os.environ.get("TRANSLATOR_DEVICE", "").strip().lower()
    forced_whisper = os.environ.get("TRANSLATOR_WHISPER_BACKEND", "").strip().lower()
    use_cuda = (forced_dev == "cuda" or
                (not forced_dev and ctranslate2.get_cuda_device_count() > 0))

    if use_cuda:
        # CTranslate2's CUDA path is the best option for both stages.
        WHISPER_BACKEND = "ct2"
        DEVICE, COMPUTE_TYPE = "cuda", "float16"  # fp16 tensor cores; never bf16
        BACKEND_DESC = "CUDA float16"
        return

    DEVICE, COMPUTE_TYPE = "cpu", "int8"  # CT2 stages (Opus-MT at minimum)

    import importlib.util
    import platform
    apple_gpu = (sys.platform == "darwin" and platform.machine() == "arm64"
                 and importlib.util.find_spec("mlx_whisper") is not None)
    if apple_gpu and forced_whisper != "ct2":
        # CTranslate2 has no Metal backend; MLX runs Whisper on the GPU.
        # Opus-MT stays on CT2/CPU — it's tiny (~50-150 ms even on CPU).
        WHISPER_BACKEND = "mlx"
        BACKEND_DESC = "Metal GPU (MLX)"
    else:
        WHISPER_BACKEND = "ct2"
        BACKEND_DESC = "CPU int8"
