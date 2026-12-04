"""Scoring for optional-value extraction (value or None per document per field)."""
import re
from collections import Counter


def norm(s: str | None) -> str | None:
    """Comparison form: casefold, collapse whitespace, drop edge punctuation. None stays None."""
    if s is None:
        return None
    return re.sub(r"\s+", " ", s).strip(" \t.,;:\"'").casefold()


def outcome(pred: str | None, gold: str | None, lenient: bool = False) -> str:
    p, g = norm(pred), norm(gold)
    if g is None:
        return "correct_none" if p is None else "false_positive"
    if p is None:
        return "missed"
    if p == g or (lenient and (p in g or g in p)):
        return "correct_value"
    return "wrong_value"


def summarize(preds: dict[str, str | None], golds: dict[str, str | None], lenient: bool = False) -> dict:
    c = Counter(outcome(preds[d], golds[d], lenient) for d in golds)
    tp = c["correct_value"]
    n_pred = tp + c["wrong_value"] + c["false_positive"]
    n_gold = tp + c["wrong_value"] + c["missed"]
    prec = tp / n_pred if n_pred else float("nan")
    rec = tp / n_gold if n_gold else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    n = len(golds)
    return dict(
        n=n, acc=(tp + c["correct_none"]) / n, precision=prec, recall=rec, f1=f1,
        **{k: c[k] for k in ("correct_value", "correct_none", "wrong_value", "missed", "false_positive")},
    )
