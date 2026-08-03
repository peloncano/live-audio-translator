# Architecture

## Data flow

```
Focusrite mic
   │  16 kHz mono int16, 1024-frame buffers (~64 ms)
   ▼
InputStream thread (translator/audio.py)
   │  pause-based utterance segmentation:
   │    buffer while peak ≥ SILENCE_PEAK; cut on 0.9 s silence;
   │    10 s cap cuts at quietest point in last 2 s, remainder carried over;
   │    0.3 s pre-roll; blip rejection; tail flush on Stop
   ▼
queue.Queue (int16 bytes per utterance)
   ▼
InferenceWorker thread (translator/engine.py)
   │  int16 → float32 [-1, 1]
   │  Stage 1: Whisper large-v3-turbo via the per-platform adapter
   │           (translator/backends.py, chosen by config.resolve_backend():
   │            CT2/CUDA fp16 · MLX/Metal on Apple Silicon · CT2/CPU int8)
   │           task="transcribe", language fixed or auto, beam 1, vad OFF,
   │           initial_prompt = domain seed + rolling transcript tail (D14)
   │  Stage 2: translation via the model adapter in translator/mt.py
   │           (Opus-MT / NLLB-600M / MADLAD-3B, auto-picked per machine —
   │            D15; cuda fp16 or cpu int8)
   │           fed complete sentences only (textflow.py buffers fragments, D14)
   │           sentencepiece encode → translate_batch(beam 2) → decode
   │  Every result is also archived to data/translator.db (store.py writer
   │  thread — off the hot path, D16)
   ▼
callbacks → gui.py (marshalled via .after onto the Tk main thread)
   ├── input pane   +  server.broadcast("input", text)
   └── output pane  +  server.broadcast("translation", text)
                            ▼
                    TranscriptServer (translator/webserver.py)
                    ThreadingHTTPServer + SSE, port 8765, LAN only
                            ▼
                    phones: /  /input  /translation
```

## Threads

| Thread | Lives in | Purpose | Lifetime |
|---|---|---|---|
| Tk main | gui.py | all widget access | app lifetime |
| Idle monitor (`InputStream`, no queue) | audio.py | level meter while stopped | stopped ↔ started around translation runs |
| Recorder (`InputStream`, with queue) | audio.py | capture + segmentation | per Start/Stop |
| `InferenceWorker` | engine.py | GPU pipeline | per Start/Stop |
| HTTP server + one thread per request | webserver.py | pages + SSE streams | app lifetime |

Coordination: one `threading.Event` per Start/Stop cycle (recorder +
inference share it), a separate event for the monitor, `queue.Queue` between
recorder and inference. Workers never touch Tk; all UI mutations are wrapped
in `self.after(0, ...)`. The monitor and recorder can't overlap because they
open the same device — gui.py sequences them.

Models are owned by `TranslationEngine` and survive Stop/Start (loaded once,
~2 GB VRAM total: turbo ≈1.6 GB + Opus-MT ≈0.15 GB, fp16).

## Web server protocol

- Every broadcast event gets an incrementing integer id; history keeps the
  last `MAX_HISTORY` (1000) events **in memory only**.
- `GET /events` (SSE): no `Last-Event-ID` header → start from now;
  with the header (browser auto-reconnect) → replay only missed events.
  Keepalive comment every 15 s. `{"kind":"clear"}` tells pages to wipe.
- `GET /history`: JSON snapshot `{"events":[{id,kind,text}...]}` — used by
  the "Show earlier text" button, which client-side-filters to ids below the
  first live id so nothing duplicates.
- Pages are a single embedded HTML template; `__TOKEN__` string replacement
  (not str.format — the CSS/JS braces would collide).

## Latency budget (typical)

| Step | Time |
|---|---|
| Utterance ends → pause detected | 0.9 s |
| Whisper turbo, ≤10 s audio | 0.3–1.5 s (CUDA / M-series Metal) |
| Opus-MT translation | 0.05–0.15 s |
| SSE push to phones | ~instant on LAN |

Perceived: transcript lands ~1.5–2.5 s after the speaker pauses; the
translation trails by up to one sentence (it waits for sentence-final
punctuation — D14). Continuous speech is cut every ≤10 s regardless.

## Testing

- `tests/test_segmentation.py` — `InputStream` with a mocked PyAudio: pause
  cuts, blip rejection, dip-targeted cap split, **lossless** guarantees,
  stop-flush, silence. Run whenever segmentation logic changes.
- `tests/test_webserver.py` — real server on port 8899: routes, fresh-join
  (no backlog), `/history`, `Last-Event-ID` resume, operator clear.
- `tests/test_textflow.py` — sentence splitter behind translation buffering
  (fragments held, verse references like "Lucas 12.24" not split).
- GPU pipeline was validated live in-session (Spanish sentence → correct
  English, 140 ms warm); there is no automated GPU test — model load takes
  seconds and needs the hardware.
- GUI has no automated tests; verify by running the app.
