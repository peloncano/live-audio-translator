# Accuracy & reliability plan

Follow-up to the live sermon test (D14) and the "what would make this more
reliable?" review (2026-08-02). The mic upgrade is handled by the user and
is out of scope here. Remaining error budget after D13/D14: translation
quality (Opus-MT literalism) is the weakest link; ASR is near the local
ceiling; operational robustness has known gaps (silent download hang,
no persistence, no worker recovery).

Phases are ordered by value-per-effort. B and C are conditional — only if
the phase before them leaves visible quality gaps.

Status legend: [ ] not started · [~] in progress · [x] done

## Phase A — Better translation model (roadmap item 2)  [~] (code done — D15; MADLAD conversion/benchmark pending)

Swap/upgrade stage 2. Candidates, both CTranslate2-convertible and fully
local:

| Model | Size (int8) | Notes |
|---|---|---|
| NLLB-200-distilled-600M | ~0.6 GB | Safe latency everywhere incl. M4 CPU; big quality step over Opus-MT |
| MADLAD-400-3B-MT | ~3 GB | Best local MT quality; T5-based (`<2en>` target prefix); needs the latency benchmark on M4 CPU before adoption there |

Work items:

- [x] **Stage-2 adapter layer** (`translator/mt.py`, D15): `OpusMT`,
      `NLLB`, `MADLAD` behind one surface
      (`load(on_status)` / `translate(text, src_lang) → text`).
      `config.TRANSLATOR_MODEL` selects; per-model dirs under `models/`.
- [x] **Conversion tooling**: `setup_translator.py [opus-mt|nllb-600m|madlad-3b]`.
- [x] **A/B benchmark harness** (`tests/bench_translation.py`, manual — not
      CI): all installed models over the D14 failure set + optional private
      sentences (git-ignored `bench_sentences*.txt`), side by side with
      latency.
- [x] **Per-machine default**: auto prefers madlad-3b on CUDA, nllb-600m on
      CPU/Apple; `TRANSLATOR_MT` forces. Opus-MT remains the fallback.
- [x] **Multilingual consequence**: static `TRANSLATABLE` removed;
      translatability comes from the selected adapter's `sources`.
- [ ] **MADLAD-3B**: convert + benchmark on both machines (12 GB download —
      deferred; the adapter code is in place and mirrors NLLB).

Budget check (fits, no new hardware): RTX 2080 Ti 11 GB = Whisper 1.6 GB +
MADLAD int8 ~3 GB; M4 unified memory comfortably holds either candidate.

Acceptance: correct rendering of the D14 failure set (idioms like
"pajaritos cafecitos", pronoun reference, register) at ≤ ~0.5 s/sentence
on CUDA and ≤ ~1.5 s/sentence on the M4.

## Phase B — LLM-as-translator (conditional on A)  [ ]

Only if Phase A still shows visible quality gaps on real sermons.

- Small instruct model (Gemma-3-4B / Qwen-4B class, int4) as a stage-2
  option: MLX-LM on Apple Silicon, llama.cpp (CUDA) on Windows — another
  per-machine backend behind the same stage-2 adapter surface.
- Prompt = fixed glossary/domain instructions + rolling previous
  sentences + the sentence to translate. This is the only local option
  that uses cross-sentence context in the translation itself.
- Risks to evaluate before adopting: hallucination/paraphrase drift on a
  live feed, latency (~1–2 s/sentence), VRAM contention on the 2080 Ti
  (fits: 1.6 + ~2.5 GB, but measure).

## Phase C — Hybrid cloud MT, off by default (conditional)  [ ]

Keeps the local-first design; buys top-tier translation quality when
internet happens to be available. **Never sends audio — text only.**

- `config.TRANSLATION_SERVICE = "local"` (default) | `"deepl"` | …;
  API key via env var, never committed.
- Async call with a hard ~2 s timeout → on timeout/error/offline, fall
  back to the local stage-2 model transparently (status bar notes which
  path served the last sentence).
- Cost reality: a full sermon is tens of thousands of characters —
  pennies per service at typical MT API pricing.
- Privacy/documentation: README must state exactly what leaves the
  machine (transcribed text of the selected language, nothing else) and
  that the default remains fully local.

## Phase D — Operational reliability  [x] (D16)

"Never fails on a Sunday" items, from failures already observed:

- [x] **Model download progress + stall detection**
      (`backends.download_with_progress`): byte progress on the status
      bar; no new bytes for `DOWNLOAD_STALL_SECONDS` (90) → actionable
      error; next Start resumes from cached bytes.
- [x] **Worker auto-recovery**: one automatic `engine.reset()` + reload on
      a fatal error (announced in the status bar); a second failure
      surfaces via `on_fatal` as before.
- [x] **Pipeline watchdog** (gui): mic heard speech recently but no worker
      signal for `WATCHDOG_SECONDS` (180) → status-bar warning. No
      auto-restart — operator decides.
- [x] **SQLite persistence** (`translator/store.py`, CI-tested):
      `sessions`/`utterances`/`settings`, WAL, dedicated writer thread —
      hot path only enqueues. Device/language restore on launch; sermon
      text survives crash/restart at `data/translator.db` (git-ignored).
      Export-to-text can read from the DB later (roadmap item 5 rest).

## Explicitly out of scope

- Mic/audio-interface upgrade (user handles).
- Whisper model changes: turbo + D14 context prompting is near the local
  ASR ceiling; revisit only if Phase A/B leave ASR as the visible
  bottleneck (then benchmark full `large-v3` at 3–5× the latency).
- Full cloud speech-translation streaming (word-by-word partial captions
  are a different UX and an internet dependency during live services).

## Suggested order

Phase A and Phase D in parallel (D's download-progress item first — it's
small and removes the worst first-run failure), then judge B/C against
real-sermon results from A's benchmark harness.
