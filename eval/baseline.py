"""Regex-only baseline: what you get without a model. Sets the bar the model must clear."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from extractor.dates import parse_date  # noqa: E402
from extractor.pipeline import clean_name  # noqa: E402

_NAME = r"((?:[A-Z0-9][\w&.'’\-]*,?\s+){0,7}?[A-Z0-9][\w&.'’\-]*)"


def _role(text: str, role: str) -> str | None:
    m = re.search(_NAME + r"\s*,?\s+as\s+(?:the\s+|an?\s+)?" + role, text, re.I)
    if not m:
        return None
    name = re.split(r"\b(?:among|between|and|by)\b", m.group(1), flags=re.I)[-1]
    return clean_name(name)


def predict(text: str) -> dict[str, str | None]:
    head = text[:1500]
    m = re.search(r"(?:dated|date[d]?\s+as\s+of|dated\s+as\s+of)\s+(.{0,40})", head, re.I)
    return {
        "borrower": _role(head, r"(?:the\s+)?Borrower"),
        "admin_agent": _role(head, r"Administrative\s+Agent"),
        "execution_date": parse_date(m.group(1)) if m else None,
    }
