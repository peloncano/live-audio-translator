# Unit tests for pause-based utterance segmentation (translator/audio.py),
# run against a mocked PyAudio stream — no hardware needed.
#
#   .\.venv\Scripts\python.exe tests\test_segmentation.py
import os
import queue
import sys
import threading
from unittest.mock import patch, MagicMock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from translator import audio, config  # noqa: E402

BUF = config.FRAMES_PER_BUFFER
BPS = config.SAMPLE_RATE / BUF  # buffers per second (~15.6)

SILENT = (np.zeros(BUF, dtype=np.int16)).tobytes()
LOUD   = (np.full(BUF, 8000, dtype=np.int16)).tobytes()
QUIET  = (np.full(BUF, 400, dtype=np.int16)).tobytes()   # above threshold, but soft


def run_scenario(buffers):
    """Feed a scripted buffer sequence through InputStream; return emitted chunks."""
    chunks = queue.Queue()
    stop = threading.Event()
    seq = iter(buffers)

    def fake_read(n, exception_on_overflow=False):
        try:
            return next(seq)
        except StopIteration:
            stop.set()          # script exhausted -> loop exits, tail flushes
            return SILENT

    fake_stream = MagicMock()
    fake_stream.read = fake_read
    fake_pa = MagicMock()
    fake_pa.open.return_value = fake_stream

    with patch.object(audio.pyaudio, "PyAudio", return_value=fake_pa):
        s = audio.InputStream(0, stop, chunk_queue=chunks)
        s.run()  # run synchronously

    out = []
    while not chunks.empty():
        out.append(chunks.get())
    return out


def n_bufs(seconds):
    return int(seconds * BPS)


# 1) speech followed by a pause -> exactly one utterance
scenario = [SILENT] * n_bufs(1.0) + [LOUD] * n_bufs(2.0) + [SILENT] * n_bufs(1.5)
chunks = run_scenario(scenario)
assert len(chunks) == 1, f"expected 1 utterance, got {len(chunks)}"
dur = len(chunks[0]) / 2 / config.SAMPLE_RATE
assert 2.0 <= dur <= 3.5, f"utterance duration {dur:.2f}s out of range"
print(f"1) pause cut OK: one {dur:.2f}s utterance")

# 2) short blip -> discarded
chunks = run_scenario([SILENT] * 10 + [LOUD] * 2 + [SILENT] * n_bufs(1.5))
assert len(chunks) == 0, f"blip should be discarded, got {len(chunks)}"
print("2) blip rejection OK")

# 3) continuous loud speech with a QUIET dip placed inside the cap-split
#    window -> the split must land on the dip, and NO audio may be lost.
dip_at = n_bufs(config.MAX_UTTERANCE_SECONDS - 1.0)   # 1 s before the cap
long_speech = [LOUD] * n_bufs(config.MAX_UTTERANCE_SECONDS + 4)
long_speech[dip_at] = QUIET
chunks = run_scenario(long_speech + [SILENT] * n_bufs(1.5))
assert len(chunks) == 2, f"expected 2 chunks, got {len(chunks)}"
d0 = len(chunks[0]) / 2 / config.SAMPLE_RATE
expected_cut = dip_at / BPS
assert abs(d0 - expected_cut) < 0.15, \
    f"cut at {d0:.2f}s, expected the quiet dip at {expected_cut:.2f}s"
total_speech_bytes = len(long_speech) * BUF * 2
total_emitted = sum(len(c) for c in chunks)
lost = total_speech_bytes - total_emitted
assert lost <= n_bufs(0.1) * BUF * 2, f"audio lost across cap split: {lost} bytes"
print(f"3) smart cap split OK: cut at {d0:.2f}s (dip at {expected_cut:.2f}s), "
      f"no speech lost")

# 4) no dip at all (uniform loud speech) -> still splits, still lossless
uniform = [LOUD] * n_bufs(config.MAX_UTTERANCE_SECONDS + 4)
chunks = run_scenario(uniform + [SILENT] * n_bufs(1.5))
assert len(chunks) == 2
# emitted >= speech bytes (chunks may include trailing pause silence)
assert sum(len(c) for c in chunks) >= len(uniform) * BUF * 2, "audio lost"
print("4) uniform-speech cap split OK: lossless")

# 5) stop mid-sentence -> tail flushed
chunks = run_scenario([SILENT] * 5 + [LOUD] * n_bufs(1.0))
assert len(chunks) == 1, f"tail should flush on stop, got {len(chunks)}"
print("5) stop-flush OK")

# 6) pure silence -> nothing
assert run_scenario([SILENT] * n_bufs(3.0)) == []
print("6) silence OK")

# 7) LinearResampler: a ramp must stay a ramp across buffer boundaries (no
#    seams) and total output length must match the rate ratio (no time lost).
for native in (48000, 44100):
    nbuf = round(BUF * native / config.SAMPLE_RATE)
    total_in = nbuf * 40  # ~2.5 s of audio in ~64 ms buffers
    ramp = np.linspace(-30000, 30000, total_in).astype(np.int16)
    r = audio.LinearResampler(native, config.SAMPLE_RATE)
    out = b"".join(r.process(ramp[i:i + nbuf].tobytes())
                   for i in range(0, total_in, nbuf))
    out = np.frombuffer(out, dtype=np.int16)
    expected_n = total_in * config.SAMPLE_RATE / native
    assert abs(len(out) - expected_n) <= 2, \
        f"{native}: {len(out)} samples out, expected ~{expected_n:.0f}"
    steps = np.diff(out.astype(np.float32))
    assert steps.max() - steps.min() <= 3, \
        f"{native}: seam in resampled ramp (step spread {steps.max()-steps.min()})"
    print(f"7) resampler OK at {native} Hz: {len(out)} samples, seamless ramp")


def run_scenario_native(buffers, native):
    """Like run_scenario, but the mocked device refuses 16 kHz so the
    recorder must fall back to native-rate capture + software resampling."""
    chunks = queue.Queue()
    stop = threading.Event()
    seq = iter(buffers)
    nbuf = round(BUF * native / config.SAMPLE_RATE)
    silent = np.zeros(nbuf, dtype=np.int16).tobytes()

    def fake_read(n, exception_on_overflow=False):
        assert n == nbuf, f"read {n} frames, expected native-sized {nbuf}"
        try:
            return next(seq)
        except StopIteration:
            stop.set()
            return silent

    fake_stream = MagicMock()
    fake_stream.read = fake_read

    def fake_open(**kwargs):
        if kwargs.get("rate") == config.SAMPLE_RATE:
            raise OSError("[Errno -9997] Invalid sample rate")  # CoreAudio/ALSA
        assert kwargs.get("rate") == native
        return fake_stream

    fake_pa = MagicMock()
    fake_pa.open.side_effect = fake_open
    fake_pa.get_device_info_by_index.return_value = {"defaultSampleRate": float(native)}

    with patch.object(audio.pyaudio, "PyAudio", return_value=fake_pa):
        s = audio.InputStream(0, stop, chunk_queue=chunks)
        s.run()

    out = []
    while not chunks.empty():
        out.append(chunks.get())
    return out


# 8) device that refuses 16 kHz (macOS/Linux) -> capture at 48 kHz, resample;
#    the emitted utterance must be 16 kHz-sized and nothing may be lost.
native = 48000
nbuf48 = round(BUF * native / config.SAMPLE_RATE)
SILENT48 = np.zeros(nbuf48, dtype=np.int16).tobytes()
LOUD48 = np.full(nbuf48, 8000, dtype=np.int16).tobytes()
chunks = run_scenario_native(
    [SILENT48] * n_bufs(1.0) + [LOUD48] * n_bufs(2.0) + [SILENT48] * n_bufs(1.5),
    native)
assert len(chunks) == 1, f"expected 1 utterance from native-rate device, got {len(chunks)}"
dur = len(chunks[0]) / 2 / config.SAMPLE_RATE
assert 2.0 <= dur <= 3.5, f"native-rate utterance {dur:.2f}s out of range (16 kHz math)"
print(f"8) native-rate fallback OK: 48 kHz capture -> one {dur:.2f}s utterance at 16 kHz")

print("ALL SEGMENTATION TESTS PASSED")
