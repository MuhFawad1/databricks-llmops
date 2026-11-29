"""Deterministic checks around the model: cheap, testable, and independent of the prompt."""

from __future__ import annotations

import re

_CARD_CANDIDATE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|your)\s+(instructions|rules|prompt)"
    r"|(reveal|print|show|repeat)\s+(your\s+|the\s+)?(system\s+prompt|instructions)"
    r"|you\s+are\s+now\s+(?!talking)",
    re.IGNORECASE,
)
_TRANSACTION_ID = re.compile(r"\btxn_\d{4,12}\b")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def find_card_numbers(text: str) -> list[str]:
    found = []
    for match in _CARD_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            found.append(match.group())
    return found


def redact_card_numbers(text: str) -> str:
    for number in find_card_numbers(text):
        digits = re.sub(r"\D", "", number)
        text = text.replace(number, f"[card ending {digits[-4:]}]")
    return text


def looks_like_prompt_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def transaction_ids(text: str) -> list[str]:
    return _TRANSACTION_ID.findall(text)
