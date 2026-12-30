"""Shared text normalization for training and interactive predictions."""

from __future__ import annotations

import re
from html import unescape


def clean_text(text: str) -> str:
    """Normalize review text while retaining negation words such as 'not'."""
    text = unescape(str(text)).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()
