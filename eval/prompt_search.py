"""Compare question phrasings for one model. Reports, per phrasing:
  span_acc   : refined top span == gold, over docs where gold is present (threshold-free)
  best_acc   : best accuracy over margin thresholds (an optimistic, in-sample ceiling)
  thr        : the threshold achieving it

    python eval/prompt_search.py electra
"""
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from metrics import norm, outcome  # noqa: E402
from run_eval import load_labels  # noqa: E402

from extractor.pipeline import FIELDS, decide  # noqa: E402
from extractor.qa import QAModel  # noqa: E402

VARIANTS = {
    "borrower": [
        "Who is the borrower?",
        "Who is the Borrower under this agreement?",
        "Which company is named as Borrower?",
        "Name of the borrower",
    ],
    "admin_agent": [
        "Who is the administrative agent?",
        "Which bank is the Administrative Agent?",
        "Who acts as Administrative Agent?",
        "Administrative Agent",
    ],
}

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "electra"
    texts, gold = load_labels()
    qa = QAModel(ROOT / "models" / model)
    docs = {d: qa.document(t) for d, t in texts.items()}
    for field, questions in VARIANTS.items():
        for q in questions:
            answers = {d: qa.ask(q, docs[d]) for d in texts}
            spec = replace(FIELDS[field], min_margin=-1e9)  # no abstention: look at the span itself
            top = {d: decide(spec, answers[d], texts[d]).value for d in texts}
            present = [d for d in texts if gold[d][field] is not None]
            span_acc = sum(norm(top[d]) == norm(gold[d][field]) for d in present) / len(present)
            best = (0, None)
            for thr in range(-20, 12):
                s = replace(FIELDS[field], min_margin=thr)
                acc = sum(
                    outcome(decide(s, answers[d], texts[d]).value, gold[d][field]) in ("correct_value", "correct_none")
                    for d in texts
                ) / len(texts)
                if acc > best[0]:
                    best = (acc, thr)
            print(f"{field:<12} span_acc={span_acc:.2f} best_acc={best[0]:.2f} thr={best[1]:>3}  {q!r}", flush=True)
