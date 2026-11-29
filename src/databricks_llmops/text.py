"""Tokenising shared by the local retriever and the scripted model."""

from __future__ import annotations

import re
from itertools import pairwise

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD = re.compile(r"[a-z0-9]+")
_SUFFIXES = ("ations", "ation", "ings", "ing", "ures", "ure", "ions", "ion", "ed", "es", "s")


def stem(word: str) -> str:
    """Light suffix stripping: 'rejecting', 'rejects' -> 'reject'; 'closure', 'closed' -> 'clos'."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def terms(text: str) -> list[str]:
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in ENGLISH_STOP_WORDS]


def analyzer(text: str) -> list[str]:
    """Stemmed unigrams and bigrams for TF-IDF."""
    tokens = terms(text)
    return tokens + [f"{a} {b}" for a, b in pairwise(tokens)]
