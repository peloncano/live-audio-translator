# ============================================================================
#  One-time setup: download Helsinki-NLP/opus-mt-es-en and convert it to
#  CTranslate2 format so live_translator.py can run it on the GPU in fp16.
#
#  Usage:  .\.venv\Scripts\python.exe setup_translator.py
#  Needs:  pip install torch transformers sentencepiece   (torch CPU is fine —
#          it is only used to read the weights during conversion)
# ============================================================================
import os
import shutil

from huggingface_hub import hf_hub_download
from ctranslate2.converters import TransformersConverter

MODEL_ID   = "Helsinki-NLP/opus-mt-es-en"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "opus-mt-es-en-ct2")

print(f"Converting {MODEL_ID} -> {OUTPUT_DIR} (float16) ...", flush=True)
TransformersConverter(MODEL_ID).convert(OUTPUT_DIR, quantization="float16", force=True)

# The converter emits the model weights + vocabulary, but not the two
# SentencePiece tokenizer files — fetch those separately from the same repo.
for fname in ("source.spm", "target.spm"):
    path = hf_hub_download(MODEL_ID, fname)
    shutil.copy(path, os.path.join(OUTPUT_DIR, fname))
    print(f"  copied {fname}", flush=True)

print("Done. The live translator will now use this model for es -> en.")
