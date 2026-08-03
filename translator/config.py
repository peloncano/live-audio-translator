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
# DEVICE / COMPUTE_TYPE are resolved per-machine by resolve_backend() below
# (engine.py calls it after apply_platform_shims()). CUDA GPU → fp16 (never
# bf16 — the primary machine's RTX 2080 Ti is Turing); no CUDA (macOS,
# non-NVIDIA) → CPU int8. Override with TRANSLATOR_DEVICE=cpu|cuda.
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
PAUSE_SECONDS         = 0.6   # silence gap that ends an utterance
MAX_UTTERANCE_SECONDS = 10    # soft cap — reached only during unbroken speech
CAP_SPLIT_WINDOW      = 2.0   # at the cap, cut at the quietest moment within
                              # this trailing window; the audio after the cut
                              # is carried into the next utterance (no loss)
PRE_ROLL_SECONDS      = 0.3   # audio kept before speech onset (word attacks)
MIN_VOICED_SECONDS    = 0.3   # discard blips with less voiced audio than this

# ------------------------------- Web server --------------------------------
WEB_PORT = 8765                       # phones open http://<this-pc-ip>:8765

# -------------------------------- Paths ------------------------------------
PROJECT_ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRANSLATOR_DIR = os.path.join(PROJECT_ROOT, "models", "opus-mt-es-en-ct2")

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

# Languages stage 2 can translate to English (code -> converted model dir).
# To add a language: convert its Opus-MT model (see setup_translator.py) and
# add an entry here.
TRANSLATABLE = {"es": TRANSLATOR_DIR}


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
    """Pick (DEVICE, COMPUTE_TYPE) for this machine. Idempotent.

    Must run AFTER apply_platform_shims(): the CUDA libraries have to be on
    the loader path before ctranslate2 probes for devices. TRANSLATOR_DEVICE
    forces the choice ("cpu", or "cuda" to fail loudly if CUDA is broken).
    """
    global DEVICE, COMPUTE_TYPE
    if DEVICE is not None:
        return DEVICE, COMPUTE_TYPE

    import ctranslate2  # deferred: only safe to import once shims are applied

    forced = os.environ.get("TRANSLATOR_DEVICE", "").strip().lower()
    use_cuda = (forced == "cuda" or
                (not forced and ctranslate2.get_cuda_device_count() > 0))
    if use_cuda:
        DEVICE, COMPUTE_TYPE = "cuda", "float16"  # fp16 tensor cores; never bf16
    else:
        DEVICE, COMPUTE_TYPE = "cpu", "int8"      # quantized CPU path
    return DEVICE, COMPUTE_TYPE
