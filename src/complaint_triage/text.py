"""Text cleaning shared by training, deduplication and prediction."""

import hashlib
import re

# The regulator replaces personal details with runs of X, and amounts with {$100.00}.
_REDACTION = re.compile(r"\b[xX]{2,}\b")
_NOT_LETTERS = re.compile(r"[^a-z\s]+")
_SPACE = re.compile(r"\s+")

MIN_WORDS = 5


def clean(text: str) -> str:
    """Lowercase words only: redactions, numbers and punctuation are removed."""
    text = _REDACTION.sub(" ", text).lower().replace("'", "").replace("\u2019", "")
    return _SPACE.sub(" ", _NOT_LETTERS.sub(" ", text)).strip()


def fingerprint(cleaned: str) -> bytes:
    """Equal for complaints that differ only in redactions, numbers and punctuation."""
    return hashlib.blake2b(cleaned.encode(), digest_size=12).digest()


def too_short(cleaned: str) -> bool:
    return len(cleaned.split()) < MIN_WORDS
