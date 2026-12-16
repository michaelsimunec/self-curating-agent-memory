"""What the memory refuses to keep, unless the person explicitly asks."""

from __future__ import annotations

import re

SECRET_PATTERNS = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "a private key"),
    (re.compile(r"\b(?:sk|pk|ghp|gho|xox[abp])[-_][A-Za-z0-9_-]{16,}"), "an API key or token"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "a cloud access key"),
    (re.compile(r"(?i)\b(?:password|passcode|passwd|pwd)\b\s*(?:is|=|:)\s*\S+"), "a credential"),
    (re.compile(r"(?i)\b(?:secret|api[ _-]?key|token)\b\s*(?:is|=|:)\s*\S{4,}"), "a credential"),
    (re.compile(r"(?<![\d.-])\d{9}(?![\d-]|\.\d)"), "a government number"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "a government number"),
    (re.compile(r"\b\d{3} \d{3} \d{3}\b"), "a government number"),
)
SENSITIVE_TERMS = re.compile(
    r"(?i)\b(diagnos\w*|medication|therapy|religio\w*|sexual orientation|ethnic\w*|political(?:ly)? (?:party|affiliation)|"
    r"union member\w*|criminal record|immigration status)\b"
)
EXPLICIT_ASK = re.compile(r"(?i)\b(remember|keep in mind|please note|make a note)\b")


def luhn_ok(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        flip = not flip
    return total % 10 == 0


def has_card_number(text: str) -> bool:
    for m in re.finditer(r"\b(?:\d[ -]?){13,19}\b", text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            return True
    return False


def secret_reason(text: str) -> str | None:
    """Why this text must never be stored, or None. Applies even when asked."""
    for pattern, reason in SECRET_PATTERNS:
        if pattern.search(text):
            return reason
    if has_card_number(text):
        return "a payment card number"
    return None


def sensitive_reason(text: str, source_text: str = "") -> str | None:
    """A sensitive-category match, allowed only when the person asked to keep it."""
    if SENSITIVE_TERMS.search(text) and not EXPLICIT_ASK.search(source_text):
        return "sensitive-category data"
    return None
