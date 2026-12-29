"""Deployable preprocessing profiles (ML-06).

Every step here must be reproducible exactly in TypeScript (RULES section 3):
regex + shared JSON maps only, no NLTK/Sastrawi in the deployed path.
This is form normalization, never keyword matching (RULES section 1).

P-min : strip_html, url_token, mention_token, casefold, collapse_ws
P-full: unicode_nfkc, homoglyph_map, strip_html, url_token, mention_token,
        casefold, separator_join, leet_map, slang_map, stopword_removal,
        collapse_ws
Stemming is intentionally absent: deployable only via an exported stem_map
(D-006), to be decided by Exp 3 ablation.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"

# Cyrillic/Greek lookalikes -> Latin. Shared with TypeScript via config export.
HOMOGLYPH_MAP = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
    "к": "k", "м": "m", "н": "h", "т": "t", "в": "b", "і": "i", "ѕ": "s",
    "ј": "j", "ԁ": "d", "ɡ": "g", "ⅼ": "l",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Х": "X", "У": "Y",
    "К": "K", "М": "M", "Н": "H", "Т": "T", "В": "B", "І": "I", "Ѕ": "S",
    "α": "a", "ε": "e", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
}
LEET_MAP = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b"}
# Indonesian function words; negations (tidak/bukan/jangan/belum/tanpa) kept.
STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "pada", "adalah", "akan", "juga", "saya", "aku", "kamu", "dia", "kami",
    "kita", "mereka", "ada", "atau", "karena", "tetapi", "tapi", "saat",
    "sudah", "telah", "oleh", "sebagai", "dalam", "bisa", "lebih", "sangat",
}
try:
    SLANG_MAP: dict[str, str] = json.loads(
        (CONFIG_DIR / "normalization_map.json").read_text(encoding="utf-8")
    )
except FileNotFoundError:
    SLANG_MAP = {}

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION = re.compile(r"@\w+")
_HTML = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_SEPARATOR_RUN = re.compile(r"\b(?:\w[._\-]){2,}\w\b")
_SPACED_RUN = re.compile(r"\b(?:\w ){2,}\w\b")
_TOKEN = re.compile(r"\b\w+\b")
_AMOUNT = re.compile(r"^\d+(?:[.,]\d+)?(?:rb|ribu|jt|juta|k|m)?$")


def _separator_join(text: str) -> str:
    text = _SEPARATOR_RUN.sub(lambda m: re.sub(r"[._\-]", "", m.group(0)), text)
    return _SPACED_RUN.sub(lambda m: m.group(0).replace(" ", ""), text)


def _leet_token(token: str) -> str:
    if not (any(c.isdigit() for c in token) and any(c.isalpha() for c in token)):
        return token
    if _AMOUNT.match(token):
        return token
    if re.search(r"\d{2,}$", token):  # brand-like trailing digits, keep
        head, tail = re.match(r"^(.*?)(\d{2,})$", token).groups()
        return "".join(LEET_MAP.get(c, c) for c in head) + tail
    return "".join(LEET_MAP.get(c, c) for c in token)


def preprocess(text: str, profile: str = "P-min") -> str:
    if profile not in ("P-min", "P-full"):
        raise ValueError(f"unknown profile {profile!r}")
    s = "" if text is None else str(text)
    if profile == "P-full":
        s = unicodedata.normalize("NFKC", s)
        s = "".join(HOMOGLYPH_MAP.get(c, c) for c in s)
    s = _HTML.sub(" ", s)
    s = _URL.sub(" url ", s)
    s = _MENTION.sub(" user ", s)
    s = s.casefold()
    if profile == "P-full":
        s = _separator_join(s)
        s = _TOKEN.sub(lambda m: _leet_token(m.group(0)), s)
        if SLANG_MAP:
            s = _TOKEN.sub(lambda m: SLANG_MAP.get(m.group(0), m.group(0)), s)
        s = " ".join(w for w in s.split() if w.strip(".,!?;:") not in STOPWORDS)
    return _WS.sub(" ", s).strip()


def tokenize(text: str) -> list[str]:
    """Regex tokenization matching TF-IDF token_pattern (?u)\\b\\w\\w+\\b."""
    return re.findall(r"\b\w\w+\b", text)


PROFILES = {
    "P-min": ["strip_html", "url_token", "mention_token", "casefold", "collapse_ws"],
    "P-full": [
        "unicode_nfkc", "homoglyph_map", "strip_html", "url_token",
        "mention_token", "casefold", "separator_join", "leet_map",
        "slang_map", "stopword_removal", "collapse_ws",
    ],
}
