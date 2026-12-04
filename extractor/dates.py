"""Normalize a date phrase to ISO YYYY-MM-DD. Returns None unless day, month and year are all explicit."""
import re
from datetime import date

_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"),
            ("may",), ("june", "jun"), ("july", "jul"), ("august", "aug"),
            ("september", "sept", "sep"), ("october", "oct"), ("november", "nov"), ("december", "dec"),
        ],
        start=1,
    )
    for m in names
}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"

_PATTERNS = [
    # "October 9, 2025", "Oct. 9th 2025"
    (re.compile(rf"\b({_MON})\.?\s+{_DAY}\s*,?\s*(\d{{4}})\b", re.I), ("m", "d", "y")),
    # "9 October 2025", "28th day of May, 2023"
    (re.compile(rf"\b{_DAY}\s+(?:day\s+of\s+)?({_MON})\.?\s*,?\s*(\d{{4}})\b", re.I), ("d", "m", "y")),
    # 2025-10-09
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), ("y", "m", "d")),
    # 10/09/2025 (US month-first; day-first only when the first number can't be a month)
    (re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b"), ("a", "b", "y")),
]


def parse_date(phrase: str) -> str | None:
    for rx, order in _PATTERNS:
        m = rx.search(phrase)
        if not m:
            continue
        parts = dict(zip(order, m.groups()))
        try:
            if "a" in parts:
                a, b = int(parts["a"]), int(parts["b"])
                month, day = (b, a) if a > 12 else (a, b)
            else:
                month = _MONTHS[parts["m"].lower()] if not parts["m"].isdigit() else int(parts["m"])
                day = int(parts["d"])
            return date(int(parts["y"]), month, day).isoformat()
        except ValueError:
            return None
    return None
