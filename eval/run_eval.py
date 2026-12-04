"""Evaluate the extractor on data/labels.csv.

    python eval/run_eval.py minilm electra          # compare models, default thresholds
    python eval/run_eval.py minilm --errors         # list every miss with evidence
    python eval/run_eval.py minilm --sweep          # margin threshold sweep + leave-one-out

Raw model answers are cached per model in eval/cache/, so scoring/threshold
experiments are instant; delete the cache (or pass --refresh) after changing
the model, questions, or tokenizer.
"""
import argparse
import csv
import json
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import baseline  # noqa: E402
from metrics import outcome, summarize  # noqa: E402

from extractor.pipeline import FIELDS, decide  # noqa: E402
from extractor.qa import Answer, QAModel  # noqa: E402

CACHE = ROOT / "eval" / "cache"


def load_labels(path=ROOT / "data" / "labels.csv"):
    texts, gold = OrderedDict(), OrderedDict()
    for r in csv.DictReader(open(path, encoding="utf-8")):
        texts[r["doc_id"]] = r["text"]
        gold.setdefault(r["doc_id"], {})[r["field"]] = None if r["value"] == "None" else r["value"]
    return texts, gold


def raw_answers(model: str, texts, refresh: bool = False):
    f = CACHE / f"{model}.json"
    if f.exists() and not refresh:
        return json.loads(f.read_text())
    qa = QAModel(ROOT / "models" / model)
    out = {}
    for doc_id, text in texts.items():
        t0 = time.perf_counter()
        doc = qa.document(text)
        out[doc_id] = {}
        for name, spec in FIELDS.items():
            a = qa.ask(spec.question, doc)
            out[doc_id][name] = dict(text=a.text, start=a.start, end=a.end, span=a.span_score, null=a.null_score)
        out[doc_id]["_secs"] = time.perf_counter() - t0
    CACHE.mkdir(exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def predict(raw_doc_field: dict, field: str, text: str, margin: float | None = None) -> str | None:
    r = raw_doc_field
    a = Answer(r["text"], r["start"], r["end"], r["span"], r["null"])
    spec = FIELDS[field] if margin is None else replace(FIELDS[field], min_margin=margin)
    return decide(spec, a, text).value


def table(title, rows):
    print(f"\n{title}")
    print(f"{'field':<15}{'acc':>6}{'P':>6}{'R':>6}{'F1':>6}  ok_val ok_none wrong missed fp")
    for field, s in rows.items():
        print(
            f"{field:<15}{s['acc']:>6.2f}{s['precision']:>6.2f}{s['recall']:>6.2f}{s['f1']:>6.2f}"
            f"  {s['correct_value']:>6} {s['correct_none']:>7} {s['wrong_value']:>5} {s['missed']:>6} {s['false_positive']:>2}"
        )
    avg = sum(s["acc"] for s in rows.values()) / len(rows)
    print(f"{'macro acc':<15}{avg:>6.2f}")


def score(preds_by_field, gold, lenient=False):
    return {f: summarize(preds_by_field[f], {d: gold[d][f] for d in gold}, lenient) for f in FIELDS}


def sweep(raw, gold, texts, field):
    docs = list(gold)
    margins = sorted({round(raw[d][field]["span"] - raw[d][field]["null"], 3) for d in docs})
    cand = sorted(set(margins + [0.0] + [m + 1e-3 for m in margins]))
    def acc(ds, thr):
        return sum(outcome(predict(raw[d][field], field, texts[d], thr), gold[d][field]) in ("correct_value", "correct_none") for d in ds) / len(ds)
    print(f"\n{field}: margin threshold sweep (accuracy / fp / missed)")
    for thr in (-16, -14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 8):
        oc = [outcome(predict(raw[d][field], field, texts[d], thr), gold[d][field]) for d in docs]
        print(f"  thr={thr:>3}: acc={acc(docs, thr):.2f}  fp={oc.count('false_positive')}  missed={oc.count('missed')}")
    # leave-one-out: pick threshold on 29 docs (ties -> closest to 0), score on the held-out one
    hits = 0
    for held in docs:
        rest = [d for d in docs if d != held]
        best = max(cand, key=lambda t: (acc(rest, t), -abs(t)))
        hits += acc([held], best) == 1
    print(f"  leave-one-out tuned-threshold acc={hits / len(docs):.2f}  vs fixed thr=0 acc={acc(docs, 0):.2f}  (best in-sample={max(acc(docs, t) for t in cand):.2f})")


def errors(raw, gold, texts, model):
    print(f"\n--- errors ({model}) ---")
    for d in gold:
        for f in FIELDS:
            r = raw[d][f]
            p = predict(r, f, texts[d])
            o = outcome(p, gold[d][f])
            if o in ("correct_value", "correct_none"):
                continue
            print(f"{d} {f:<15}{o:<15} gold={gold[d][f]!r}  pred={p!r}  raw={r['text']!r}  margin={r['span'] - r['null']:+.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=["minilm"])
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--lenient", action="store_true", help="count containment (either direction) as a match")
    args = ap.parse_args()

    texts, gold = load_labels()
    n = len(gold)
    print(f"{n} docs; gold non-null: " + ", ".join(f"{f}={sum(g[f] is not None for g in gold.values())}" for f in FIELDS))

    base = {f: {d: baseline.predict(texts[d])[f] for d in gold} for f in FIELDS}
    table("regex baseline (strict)", score(base, gold))

    for m in args.models:
        raw = raw_answers(m, texts, args.refresh)
        preds = {f: {d: predict(raw[d][f], f, texts[d]) for d in gold} for f in FIELDS}
        table(f"{m} (strict, thresholds as configured)", score(preds, gold))
        if args.lenient:
            table(f"{m} (lenient containment)", score(preds, gold, lenient=True))
        secs = sorted(raw[d]["_secs"] for d in gold)
        print(f"latency/doc (3 fields): median={secs[n // 2]:.2f}s max={secs[-1]:.2f}s")
        if args.sweep:
            for f in FIELDS:
                sweep(raw, gold, texts, f)
        if args.errors:
            errors(raw, gold, texts, m)
