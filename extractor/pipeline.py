"""Field definitions and the extraction pipeline.

Adding a field = adding a FieldSpec: a question for the QA model, a normalizer
that turns the raw span into the output value (or rejects it), and an
abstention threshold on the model's no-answer margin.
"""
import re
from dataclasses import asdict, dataclass, field
from typing import Callable

from .dates import parse_date
from .entity import refine_entity
from .qa import QAModel

_EDGE = " \t\r\n,;:\"'“”‘’()[]"


def clean_name(span: str) -> str | None:
    """Trim whitespace/punctuation at the edges (keeps the '.' of 'INC.'/'N.A.')."""
    s = re.sub(r"\s+", " ", span).strip(_EDGE)
    return s if re.search(r"[A-Za-z0-9]", s) else None


@dataclass(frozen=True)
class FieldSpec:
    name: str
    question: str
    normalize: Callable[[str], str | None]
    refine: Callable[[str, int, int], tuple[int, int]] = lambda text, a, b: (a, b)  # span boundary repair
    min_margin: float = 0.0  # answer only if span_score - null_score > min_margin


FIELDS = {
    f.name: f
    for f in (
        # Borrower is present in ~all credit agreements, so a "no answer" is rarely right:
        # abstain only on a strongly negative margin (eval/run_eval.py --sweep).
        FieldSpec("borrower", "Who is the borrower?", clean_name, refine_entity, min_margin=-10.0),
        FieldSpec("admin_agent", "Who is the administrative agent?", clean_name, refine_entity),
        FieldSpec("execution_date", "What is the date of this agreement?", parse_date),
    )
}


@dataclass
class Result:
    value: str | None
    status: str  # found | no_answer | unparseable
    margin: float  # model's answer-vs-no-answer logit margin; higher = more confident
    raw: str | None = None  # span exactly as the model returned it
    evidence: tuple[int, int] | None = None  # char offsets of `raw` in the input

    def to_dict(self):
        d = asdict(self)
        if d["margin"] in (float("inf"), float("-inf")):  # empty input: keep the JSON valid
            d["margin"] = None
        return d


class Extractor:
    def __init__(self, model_dir, fields: dict[str, FieldSpec] | None = None, **qa_kwargs):
        self.qa = QAModel(model_dir, **qa_kwargs)
        self.fields = fields or FIELDS

    def extract(self, text: str) -> dict[str, Result]:
        doc = self.qa.document(text)
        out = {}
        for name, spec in self.fields.items():
            a = self.qa.ask(spec.question, doc)
            out[name] = decide(spec, a, text)
        return out


def decide(spec: FieldSpec, a, text: str) -> Result:
    """Apply abstention threshold, boundary repair and normalization to a raw model answer."""
    if a.text is None or a.margin <= spec.min_margin:
        return Result(None, "no_answer", a.margin, a.text, (a.start, a.end) if a.text else None)
    start, end = spec.refine(text, a.start, a.end)
    value = spec.normalize(text[start:end])
    if value is None:
        return Result(None, "unparseable", a.margin, a.text, (start, end))
    return Result(value, "found", a.margin, a.text, (start, end))
