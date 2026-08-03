# Unit tests for the SQLite persistence layer (translator/store.py, D16).
# Stdlib only — runs anywhere, including CI.
#
#   .\.venv\Scripts\python.exe tests\test_store.py
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from translator.store import Store  # noqa: E402

tmp = tempfile.mkdtemp()
db = os.path.join(tmp, "data", "test.db")  # missing parent dir must be created

# 1) session + utterances round-trip, FIFO ordering preserved
s = Store(db)
s.start_session("es")
s.add_utterance("hola mundo", "hello world")
s.add_utterance("segunda frase", None)          # transcript-only event
s.add_utterance(None, "flushed translation")    # translation-only event (D14)
s.end_session()
s.flush()
rows = s.session_utterances()
assert len(rows) == 3, f"expected 3 utterances, got {len(rows)}"
assert rows[0][1:] == ("hola mundo", "hello world")
assert rows[1][1:] == ("segunda frase", None)
assert rows[2][1:] == (None, "flushed translation")
assert rows[0][0] <= rows[1][0] <= rows[2][0], "timestamps out of order"
print("1) session/utterance round-trip OK")

# 2) settings upsert + read-back
s.set_setting("language", "Spanish")
s.set_setting("language", "French")   # overwrite
s.set_setting("device_label", "[1] Mic")
s.flush()
assert s.get_setting("language") == "French"
assert s.get_setting("device_label") == "[1] Mic"
assert s.get_setting("missing", "fallback") == "fallback"
print("2) settings upsert OK")

# 3) a second session: utterances attach to it, not the first
s.start_session("es")
s.add_utterance("nueva sesión", "new session")
s.flush()
rows = s.session_utterances()   # latest session by default
assert len(rows) == 1 and rows[0][1] == "nueva sesión"
print("3) second session isolation OK")

# 4) writes never raise on the caller even after close (fire-and-forget)
s.close()
s.add_utterance("after close", None)  # enqueued but never written; must not raise
print("4) post-close write is harmless OK")

# 5) data survives reopening (a crash-restart)
s2 = Store(db)
assert s2.get_setting("language") == "French"
assert len(s2.session_utterances()) == 1
s2.close()
print("5) reopen/restart survival OK")

print("ALL STORE TESTS PASSED")
