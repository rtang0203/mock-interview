"""Repair span boundaries of party names returned by a generic QA model.

SQuAD-trained models systematically (a) drop a leading article ("THE BOEING
COMPANY" -> "BOEING COMPANY"), (b) stop before the legal suffix ("JPMORGAN CHASE
BANK" | ", N.A."), and (c) run on into the descriptor ("INC. , a Delaware
corporation"). Fixing these is deterministic, so it is done here instead of
asking the model to do it.
"""
import re

_SUFFIX = re.compile(
    r"\s*,?\s*(?:N\.A\.?|L\.P\.?|L\.L\.C\.?|L\.L\.P\.?|LLC|LLP|LP|Inc\.?|Corp\.?|Ltd\.?|Co\.|S\.A\.?|N\.V\.?|PLC|NATIONAL\s+ASSOCIATION)(?![A-Za-z])",
    re.I,
)
# first lowercase connective / parenthetical that starts a descriptor: ", a Delaware corporation", "(“Bank”)", "as the Borrower"
_DESCRIPTOR = re.compile(r"\s*,?\s*(?:\(|“|\"|\ba\b|\ban\b|\bas\b)")
_ARTICLE = re.compile(r"(?:\bTHE|\bThe)\s+$")


def refine_entity(text: str, start: int, end: int) -> tuple[int, int]:
    span = text[start:end]
    m = _DESCRIPTOR.search(span)
    if m:
        end = start + m.start()
    # extend right over legal-entity suffixes the model stopped short of
    while (m := _SUFFIX.match(text, end)) and m.end() > end:
        end = m.end()
    # restore a capitalised leading article
    m = _ARTICLE.search(text, 0, start)
    if m:
        start = m.start()
    return start, end
