# ============================================================================
#  One-time setup: download a translation model and convert it to CTranslate2
#  format under models/ so the app can run it locally (stage 2 of the
#  pipeline — see translator/mt.py and D15).
#
#  Usage:  .\.venv\Scripts\python.exe setup_translator.py [opus-mt|nllb-600m|madlad-3b]
#          (default: opus-mt — the original lightweight es→en model)
#  Needs:  pip install torch transformers sentencepiece   (torch CPU is fine —
#          it is only used to read the weights during conversion)
#
#  Sizes (download → converted): opus-mt ~300 MB → ~70 MB · nllb-600m
#  ~2.5 GB → ~600 MB · madlad-3b ~12 GB → ~3 GB. The app picks the best
#  installed model automatically (config.TRANSLATOR_MODEL = "auto").
# ============================================================================
import os
import shutil
import sys

from huggingface_hub import hf_hub_download
from ctranslate2.converters import TransformersConverter

from translator import config

# key -> (HF repo, tokenizer files to copy: {repo filename: local name})
MODELS = {
    "opus-mt": ("Helsinki-NLP/opus-mt-es-en",
                {"source.spm": "source.spm", "target.spm": "target.spm"}),
    "nllb-600m": ("facebook/nllb-200-distilled-600M",
                  {"sentencepiece.bpe.model": "tokenizer.spm"}),
    "madlad-3b": ("google/madlad400-3b-mt",
                  {"sentencepiece.model": "tokenizer.spm"}),
}

key = sys.argv[1] if len(sys.argv) > 1 else "opus-mt"
if key not in MODELS:
    sys.exit(f"Unknown model '{key}'. Choose one of: {', '.join(MODELS)}")

model_id, spm_files = MODELS[key]
output_dir = config.MT_MODEL_DIRS[key]

# int8 quantization: loads on both CUDA and CPU machines; ctranslate2
# re-quantizes to the runtime compute type at load when they differ.
print(f"Converting {model_id} -> {output_dir} (int8) ...", flush=True)
TransformersConverter(model_id).convert(output_dir, quantization="int8",
                                        force=True)

# The converter emits weights + vocabulary but not the SentencePiece
# tokenizer file(s) — fetch those separately from the same repo.
for repo_name, local_name in spm_files.items():
    path = hf_hub_download(model_id, repo_name)
    shutil.copy(path, os.path.join(output_dir, local_name))
    print(f"  copied {repo_name} -> {local_name}", flush=True)

print(f"Done. Compare installed models with tests/bench_translation.py; "
      f"the app auto-selects (currently: best of {', '.join(MODELS)}).")
