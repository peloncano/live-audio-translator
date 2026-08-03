"""Sentence-boundary helper for translation buffering (see D14).

Opus-MT is a sentence-level model: fed a clause with no subject it guesses
at pronouns and register ("He did that."), so the worker holds transcript
text back until whole sentences are available and translates those.

Kept dependency-light on purpose — no numpy/model imports — so
tests/test_textflow.py runs anywhere, including CI.
"""

SENTENCE_ENDERS = ".!?…"
TRAILING_CLOSERS = "\"'”’)»]"


def split_sentences(text):
    """Split off the longest prefix of complete sentences.

    Returns (complete, remainder), both stripped; complete is "" when the
    text contains no sentence-final punctuation yet. A '.' followed by a
    digit is a decimal/verse reference (e.g. "Lucas 12.24"), not an ending.
    """
    cut = -1
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in SENTENCE_ENDERS:
            if ch == "." and i + 1 < len(text) and text[i + 1].isdigit():
                i += 1
                continue
            j = i + 1
            while j < len(text) and text[j] in TRAILING_CLOSERS:
                j += 1
            cut = j
            i = j
            continue
        i += 1
    if cut < 0:
        return "", text.strip()
    return text[:cut].strip(), text[cut:].strip()
