# Unit tests for the sentence-boundary splitter behind translation
# buffering (translator/textflow.py, D14). Pure text logic — no hardware,
# no model imports.
#
#   .\.venv\Scripts\python.exe tests\test_textflow.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from translator.textflow import split_sentences  # noqa: E402

# 1) no sentence end yet -> everything stays pending
assert split_sentences("y la primera cosa que nos manda") == \
    ("", "y la primera cosa que nos manda")
print("1) fragment held OK")

# 2) complete sentence + trailing fragment -> split at the boundary
assert split_sentences("Dios los alimenta. Y las aves") == \
    ("Dios los alimenta.", "Y las aves")
print("2) sentence/fragment split OK")

# 3) multiple sentences -> all complete ones taken together
c, r = split_sentences("¿Ha hecho usted alguna vez eso? Mirad las aves. A veces uno")
assert c == "¿Ha hecho usted alguna vez eso? Mirad las aves."
assert r == "A veces uno"
print("3) multi-sentence split OK")

# 4) exclamations and ellipsis count as sentence ends
assert split_sentences("¡Aleluya! pueden ser")[0] == "¡Aleluya!"
assert split_sentences("pueden ser palomas… y más")[0] == "pueden ser palomas…"
print("4) ! and … OK")

# 5) verse references / decimals are NOT sentence ends
assert split_sentences("Dice Lucas 12.24 que Dios") == \
    ("", "Dice Lucas 12.24 que Dios")
assert split_sentences("Dice Lucas 12.24. Y las aves") == \
    ("Dice Lucas 12.24.", "Y las aves")
print("5) verse-reference guard OK")

# 6) closing quotes/brackets stay attached to their sentence
assert split_sentences('Él dijo "ven." Y fue') == ('Él dijo "ven."', "Y fue")
print("6) closing-quote attachment OK")

# 7) empty / whitespace input
assert split_sentences("") == ("", "")
assert split_sentences("   ") == ("", "")
print("7) empty input OK")

print("ALL TEXTFLOW TESTS PASSED")
