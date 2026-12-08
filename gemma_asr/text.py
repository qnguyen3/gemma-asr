"""Multilingual Nordic + English transcript normalization (sv, en, da, no/nb/nn, fi).

Every transcript (train and eval) goes through `normalize_text` so casing, punctuation,
and markup tags do not add noise to CTC training or WER scoring:

* Unicode NFC, lowercase.
* Strips GigaSpeech-style spoken-punctuation tags (<COMMA>, <PERIOD>, etc.).
* Drops utterances containing explicit non-speech / unintelligible markers ([inaudible],
  <unk>, <music>, <noise>, (ohörbart), etc.).
* Preserves internal apostrophes between letters (e.g. English contractions `don't`, `it's`).
* Replaces all other punctuation and hyphens/underscores with spaces and collapses whitespace.
* Rejects utterances containing digits (when `drop_digits=True`) or non-Latin characters,
  avoiding ambiguous verbalizations and inflected Nordic/Finnish numerals.
"""

import re
import unicodedata
from functools import lru_cache

# Spoken-punctuation tags found in GigaSpeech and similar corpora (safe to strip)
_STRIP_TAGS_RE = re.compile(
    r"<(?:comma|period|questionmark|exclamationpoint|sil|fullstop)>",
    re.IGNORECASE,
)

# Explicit unintelligible / non-speech tags -> drop the utterance during training prep
_BAD_MARKER_RE = re.compile(
    r"(<(?:unk|noise|music|other|inaudible|laughter|applause|cough|sigh|breath)>"
    r"|\[[^\]]{1,40}\]"
    r"|\((?:inaudible|unintelligible|laughter|music|noise|applause|ohörbart|skratt|otydligt|utydelig|epäselvää)\))",
    re.IGNORECASE,
)

# Smart apostrophes / quotes -> ASCII apostrophe
_APOS_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u02bc": "'",
    "\u2032": "'",
    "`": "'",
})

# Keep letters, digits (checked separately), whitespace, and apostrophes; replace everything else with space
_NON_WORD_RE = re.compile(r"[^\w\s']|_")
# Strip apostrophes that are NOT strictly between two word characters (e.g. 'hello' -> hello, keep don't)
_EDGE_APOS_RE = re.compile(r"(?<!\w)'+|'+(?!\w)")
_DIGIT_RE = re.compile(r"\d")


@lru_cache(maxsize=4096)
def _is_allowed_char(c: str) -> bool:
    if c == "'" or ("a" <= c <= "z"):
        return True
    # Fast path for Nordic alphabets (sv, da, no, fi)
    if c in "åäöæøéèêëáàüïóòúñçšžđ":
        return True
    if not unicodedata.category(c).startswith("L"):
        return False
    return "LATIN" in unicodedata.name(c, "")


def normalize_text(text: str, drop_digits: bool = True) -> str | None:
    """Normalize a transcript. Returns None if the utterance should be discarded."""
    if not text:
        return None
    s = unicodedata.normalize("NFC", text)
    if _BAD_MARKER_RE.search(s):
        return None
    s = _STRIP_TAGS_RE.sub(" ", s)
    s = s.lower().translate(_APOS_MAP)
    s = _NON_WORD_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub("", s)
    if drop_digits and _DIGIT_RE.search(s):
        return None
    words = s.split()
    if not words:
        return None
    for w in words:
        if not all(_is_allowed_char(c) for c in w):
            return None
    return " ".join(words)


def normalize_hypothesis(text: str) -> str:
    """Lenient normalization for model output / scoring (never rejects)."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = _STRIP_TAGS_RE.sub(" ", s)
    s = s.lower().translate(_APOS_MAP)
    s = _NON_WORD_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub("", s)
    return " ".join(s.split())
