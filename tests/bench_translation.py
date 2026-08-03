# A/B benchmark for stage-2 translation models (manual tool, NOT run in CI —
# it needs converted models and takes seconds per model).
#
#   .\.venv\Scripts\python.exe tests\bench_translation.py [my_sentences.txt]
#
# Runs every installed model (models/ dirs) over an embedded eval set drawn
# from the D14 live-test failure classes, plus optional extra sentences from
# a file (one per line, Spanish). Prints translations side by side with
# per-sentence latency; quality judgment is yours. Keep private sermon
# sentences in an untracked file — do not commit them.
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from translator import engine  # noqa: E402  (resolves backend/shims first)
from translator import mt  # noqa: E402

# The D14 failure classes: idiom, pronoun reference, register, verse quote.
EVAL = [
    "Considerad los cuervos, que ni siembran ni siegan.",
    "A veces uno sale y mira cuando las personas les están dando de comer a las aves.",
    "Pueden ser palomas, pueden ser unos pajaritos cafecitos.",
    "La gracia de Dios es suficiente para todos nosotros, hoy y siempre.",
    "Hermanos, no se afanen por el día de mañana.",
]

sentences = list(EVAL)
if len(sys.argv) > 1:
    with open(sys.argv[1], encoding="utf-8") as f:
        sentences += [ln.strip() for ln in f if ln.strip()]

installed = mt.installed_models()
if not installed:
    sys.exit("No converted models found — run setup_translator.py first.")
print(f"Device: {engine.device_name()}  |  installed: {', '.join(installed)}\n")

results = {}
for key in installed:
    adapter = mt.create_translator(key)
    adapter.load(lambda msg: print(f"  {msg}"))
    adapter.translate(sentences[0], "es")  # warm-up (excluded from timing)
    timed = []
    for s in sentences:
        t0 = time.perf_counter()
        out = adapter.translate(s, "es")
        timed.append((time.perf_counter() - t0, out))
    results[key] = timed
    del adapter  # free VRAM/RAM before loading the next model

for i, s in enumerate(sentences):
    print(f"\nES: {s}")
    for key in installed:
        dt, out = results[key][i]
        print(f"  {key:<10} {dt*1000:6.0f} ms  {out}")

print("\nAverages:")
for key in installed:
    avg = sum(dt for dt, _ in results[key]) / len(sentences)
    print(f"  {key:<10} {avg*1000:6.0f} ms/sentence")
