"""Audio capture: device enumeration and the microphone reader thread."""

import sys
import threading

import numpy as np
import pyaudio

from . import config


def list_input_devices():
    """Return {'[idx] Device Name': idx} for every device with input channels."""
    devices = {}
    pa = pyaudio.PyAudio()
    try:
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if int(info.get("maxInputChannels", 0)) > 0:
                devices[f"[{i}] {info['name']}"] = i
    finally:
        pa.terminate()
    # Linux exposes dozens of ALSA aliases for the same hardware; the
    # pulse/default entries resample to any rate and follow the system's
    # chosen mic, so surface them first (the GUI defaults to the first entry).
    if sys.platform.startswith("linux"):
        preferred = {label: idx for label, idx in devices.items()
                     if "pulse" in label.lower() or "default" in label.lower()}
        devices = {**preferred, **devices}
    return devices


class LinearResampler:
    """Streaming linear-interpolation resampler for int16 mono (any ratio).

    Used when a capture device refuses 16 kHz (CoreAudio/ALSA only open at
    native rates) — audio is captured natively and downsampled here before
    segmentation, so everything downstream still sees 16 kHz. The last source
    sample is carried across process() calls, so buffer boundaries produce no
    seams and no time is dropped (total output stays within one sample of
    input_length * dst/src over the whole stream).

    No anti-alias filter; for speech feeding an ASR model that's an
    acceptable trade against a scipy dependency (revisit if transcription
    quality on native-rate devices ever looks degraded).
    """

    def __init__(self, src_rate, dst_rate):
        self.step = src_rate / dst_rate  # source samples per output sample
        self.pos = 0.0                   # next output position, in source samples
        self.prev = None                 # last source sample from the previous call

    def process(self, data):
        x = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        if x.size == 0:
            return b""
        if self.prev is not None:
            x = np.concatenate((self.prev, x))
        n = x.size
        if self.pos > n - 1:  # buffer too short to reach the next output sample
            self.pos -= n - 1
            self.prev = x[-1:]
            return b""
        count = int((n - 1 - self.pos) / self.step) + 1
        out = np.interp(self.pos + self.step * np.arange(count), np.arange(n), x)
        self.pos = self.pos + self.step * count - (n - 1)  # relative to kept sample
        self.prev = x[-1:]
        return np.clip(np.rint(out), -32768, 32767).astype(np.int16).tobytes()


class InputStream(threading.Thread):
    """Reads mic audio on a background thread.

    Two uses:
      * level monitor  (chunk_queue=None): only reports input levels, so the
        UI meter moves while idle and the user can verify the right device.
      * recorder       (chunk_queue set): additionally segments speech into
        UTTERANCES — audio is buffered while someone talks and cut when they
        pause for PAUSE_SECONDS (hard cap MAX_UTTERANCE_SECONDS), so the
        inference worker almost always receives complete sentences. A short
        pre-roll before speech onset keeps word attacks intact, and the
        buffer is flushed on Stop so the last words are never lost.

    The PyAudio stream is always closed in the finally block — clean Stop,
    window close, or device error all release the hardware.
    """

    def __init__(self, device_index, stop_event,
                 on_level=None, chunk_queue=None, on_error=None):
        super().__init__(daemon=True)
        self.device_index = device_index
        self.stop_event = stop_event
        self.on_level = on_level          # callback(float 0..1)
        self.chunk_queue = chunk_queue    # queue.Queue of int16 bytes, or None
        self.on_error = on_error          # callback(Exception)

    def _open_stream(self, pa):
        """Open at 16 kHz when the device accepts it (Windows resamples in the
        OS — the primary machine's path, unchanged), else at the device's
        native rate with software resampling (CoreAudio/ALSA refuse non-native
        rates). Returns (stream, frames_to_read, resampler_or_None)."""
        common = dict(format=pyaudio.paInt16, channels=config.CHANNELS,
                      input=True, input_device_index=self.device_index)
        try:
            stream = pa.open(rate=config.SAMPLE_RATE,
                             frames_per_buffer=config.FRAMES_PER_BUFFER, **common)
            return stream, config.FRAMES_PER_BUFFER, None
        except Exception:
            native = int(pa.get_device_info_by_index(
                self.device_index)["defaultSampleRate"])
            # Scale the read size so buffers keep the same ~64 ms cadence —
            # the segmenter's buffers-per-second timing math stays valid.
            read_frames = round(config.FRAMES_PER_BUFFER
                                * native / config.SAMPLE_RATE)
            stream = pa.open(rate=native, frames_per_buffer=read_frames, **common)
            return stream, read_frames, LinearResampler(native, config.SAMPLE_RATE)

    def run(self):
        pa = pyaudio.PyAudio()
        stream = None
        try:
            stream, read_frames, resampler = self._open_stream(pa)
            # Buffers arrive every FRAMES_PER_BUFFER/SAMPLE_RATE seconds (~64 ms)
            bufs_per_sec = config.SAMPLE_RATE / config.FRAMES_PER_BUFFER
            pause_bufs    = max(1, int(config.PAUSE_SECONDS * bufs_per_sec))
            max_bufs      = max(1, int(config.MAX_UTTERANCE_SECONDS * bufs_per_sec))
            preroll_bufs  = max(1, int(config.PRE_ROLL_SECONDS * bufs_per_sec))
            min_voiced    = max(1, int(config.MIN_VOICED_SECONDS * bufs_per_sec))
            split_window  = max(2, int(config.CAP_SPLIT_WINDOW * bufs_per_sec))

            frames = []          # buffered audio for the current utterance
            peaks = []           # per-buffer peak level, parallel to frames
            speech_seen = False  # has this utterance contained speech yet?
            silence_run = 0      # consecutive silent buffers since last speech

            def voiced(sub_peaks):
                return sum(1 for p in sub_peaks if p >= config.SILENCE_PEAK)

            def emit_all():
                """Pause detected (or Stop): ship the whole buffer."""
                nonlocal frames, peaks, speech_seen, silence_run
                # Discard blips (a door slam is loud but not speech-length)
                if voiced(peaks) >= min_voiced:
                    self.chunk_queue.put(b"".join(frames))
                frames, peaks = [], []
                speech_seen = False
                silence_run = 0

            def emit_split():
                """Cap reached mid-speech: cut at the QUIETEST buffer in the
                trailing window and carry everything after the cut into the
                next utterance — no audio is discarded, and the seam lands
                between words (or at worst at the softest point available)
                instead of slicing through one."""
                nonlocal frames, peaks, speech_seen, silence_run
                tail_start = len(frames) - split_window
                window = peaks[tail_start:]
                cut = tail_start + window.index(min(window))
                if voiced(peaks[:cut]) >= min_voiced:
                    self.chunk_queue.put(b"".join(frames[:cut]))
                frames, peaks = frames[cut:], peaks[cut:]
                speech_seen = voiced(peaks) > 0
                silence_run = 0
                for p in reversed(peaks):
                    if p < config.SILENCE_PEAK:
                        silence_run += 1
                    else:
                        break

            while not self.stop_event.is_set():
                # exception_on_overflow=False: never crash on a dropped buffer
                data = stream.read(read_frames, exception_on_overflow=False)
                if resampler is not None:
                    data = resampler.process(data)  # native rate -> 16 kHz

                samples = np.frombuffer(data, dtype=np.int16)
                peak = float(np.abs(samples).max()) / 32768.0 if samples.size else 0.0
                if self.on_level is not None:
                    self.on_level(peak)

                if self.chunk_queue is None:
                    continue  # monitor mode: levels only

                frames.append(data)
                peaks.append(peak)
                if peak >= config.SILENCE_PEAK:
                    speech_seen = True
                    silence_run = 0
                else:
                    silence_run += 1

                if not speech_seen:
                    # Waiting for speech: keep only a short rolling pre-roll
                    if len(frames) > preroll_bufs:
                        del frames[:-preroll_bufs]
                        del peaks[:-preroll_bufs]
                elif silence_run >= pause_bufs:
                    emit_all()
                elif len(frames) >= max_bufs:
                    emit_split()

            # Stop pressed mid-sentence: flush what we have so the last
            # words still get transcribed.
            if self.chunk_queue is not None and speech_seen:
                emit_all()

        except Exception as e:  # bad device, rate mismatch, unplugged, ...
            if self.on_error is not None:
                self.on_error(e)
        finally:
            try:
                if stream is not None:
                    stream.stop_stream()
                    stream.close()
            except Exception:
                pass
            pa.terminate()
            if self.on_level is not None:
                self.on_level(0.0)
