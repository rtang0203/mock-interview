# Credit-agreement metadata extraction (numpy-only inference)

Extracts `borrower`, `administrative agent`, `execution date` from the first ~1,500 characters of a
credit agreement, with an open pre-trained model (no training), running on numpy alone.

```
python scripts/fetch_model.py electra         # one-time: pinned weights from Hugging Face (~420 MB)
python -m extractor filing.txt                # JSON: value, status, margin, raw span, evidence offsets
python eval/run_eval.py electra --errors      # score against data/labels.csv, list every miss
python -m pytest tests                        # unit tests
```

## Design

| Piece | Choice | Why |
|---|---|---|
| Model | `deepset/electra-base-squad2` (CC-BY-4.0), extractive QA with a **no-answer** score | Labels are verbatim spans or `None` (7/30 admin agents, 6/30 dates have none). An extractive model returns text copied from the source — it cannot invent a name — and SQuAD 2.0 models are trained to abstain. |
| Runtime | `extractor/`: WordPiece tokenizer, BERT-style encoder, span decoder — numpy + stdlib only | Safetensors are read directly (`weights.py`), so no torch/transformers at inference. `tests/test_numpy_only.py` enforces the import rule. |
| Dates | Model finds the phrase, `dates.py` normalizes it to ISO, rejects incomplete ones | `___ May 2023` or `the Effective Date` must be `None`, not a guess. The model returned "May 2023" with margin +32; the parser correctly refuses it. |
| Names | `entity.py` repairs span boundaries | Generic QA models drop a leading "THE", stop before `, N.A.`, or run on into `, a Delaware corporation`. These are deterministic, so they are fixed in code, not by the model. |
| Abstention | `margin = best span score − no-answer score`, per-field threshold | Output carries the margin so callers can route low-confidence results to a human. |
| Output | `value`, `status` (found / no_answer / unparseable), `margin`, `raw`, `evidence` (char offsets) | A reviewer can jump to the source text; `unparseable` distinguishes "model found something we rejected" from "nothing there". |
| Long input | Sliding windows (512 tokens, 128 overlap), best span across windows, lowest null score | 2 of the 30 docs exceed one 512-token window (914 and 1004 tokens, dotted tables of contents); the same code handles full filings. |

New field = one `FieldSpec` (question, normalizer, threshold) in `pipeline.py`.

## Correctness

- **Numerical parity** with the Hugging Face reference (`scripts/check_parity.py`, needs torch, dev only): token ids and char
  offsets identical on all 30 docs plus a unicode stress string; max |logit diff| 7e-5 (electra), 4e-5 (minilm), 2e-5 (bert).
- The live `Extractor` path was re-run on all 30 docs and matches the cached scoring path exactly.
- Unit tests: date edge cases (blank day, impossible date, day-first numerics), boundary repair, tokenizer offsets, window coverage.

## Measurement (30 labeled docs, `eval/run_eval.py`)

Strict = normalized exact match (case, whitespace, edge punctuation ignored); `None` must be predicted as `None`.
`acc` counts every doc, so a correct abstention is a hit. P/R are over non-null predictions/labels.

| field | regex baseline | minilm (33M) | bert-base (110M) | **electra-base (110M)** |
|---|---|---|---|---|
| borrower acc | 0.40 | 0.40 | 0.50 | **0.83** (P .86 / R .86) |
| admin_agent acc | 0.43 | 0.60 | 0.53 | **0.90** (P 1.00 / R .87) |
| execution_date acc | 1.00 | 1.00 | 1.00 | **1.00** |
| macro acc | 0.61 | 0.67 | 0.68 | **0.91** |
| latency / doc (3 fields, CPU, fp32) | – | 0.9 s | 1.4 s | 1.5 s |

What moved the number, in order: model choice (electra ≫ bert/minilm on role questions) → boundary repair
(electra macro 0.76 → 0.86) → lower borrower abstention threshold (→ 0.91).

**Read these numbers with the caveats:** n = 30, so one doc = 3.3 points. Model, boundary rules and the borrower threshold were chosen by
looking at these same 30 docs, so 0.91 is optimistic. Leave-one-out threshold selection gives borrower 0.80 (vs 0.83 in-sample), admin 0.90, date 1.00.
Question rephrasings (`eval/prompt_search.py`) differed by ≤ 1–2 docs, i.e. noise, so the original questions stay.
A regex baseline also gets dates 24/24 + 6/6 here: **dates do not show the model's value on this set**; the model is kept because it
needs no format cue ("dated as of"), but this set cannot prove that.

### Remaining errors (8 of 90 field-values)

| doc | field | what happened | class |
|---|---|---|---|
| 03, 06, 13 | admin_agent | Text never says "Administrative Agent"; labels name the sole bank (JPMorgan "as Lender", PNC, SVB "Bank"). System abstains. | **Label convention.** Docs 05, 23, 27 are also bilateral with a lender and are labeled `None`. The two cannot both be right — needs a spec decision, not a model fix. |
| 04 | borrower | "The Borrower (Party B): Wuhan…" — returns "The Borrower" | Model; non-US contract layout |
| 05 | borrower | Picks the lender; borrower is defined as "the Company" | Model; defined-term party |
| 12 | borrower | Caption has no "as Borrower"; model picks "THE LENDERS PARTY HERETO" | Model |
| 22 | borrower | Gold `None` (borrower is "listed on Schedule I"); model returns SVB, margin +0.1 | Model, low confidence |
| 23 | borrower | Returns "limited liability company" | Model |

## Next steps, in the order I would take them

1. **Resolve the admin-agent spec** with whoever owns the labels (3 of the 8 errors, and it changes what "correct" means).
2. **Reject non-entity answers and fall back to the next-best span** (role words like "The Borrower", all-lowercase descriptors). Fixes 04 and 23 without a bigger model.
3. **More labels before more tuning.** 30 docs cannot separate changes smaller than ~3 points. Label ~150 stratified docs, freeze a held-out set, and only then touch thresholds.
4. **Bigger model** if (2) is not enough: a stronger SQuAD2 encoder (roberta-large / deberta-v3) or a small instruction LLM (Qwen2.5-1.5B) that reads roles instead of matching spans.
   Both fit the same `ask(question, doc) → Answer` seam; numpy cost is ~3–10× per doc — measure before committing.
5. **Production:** batch the three questions into one encoder pass per question (currently 3 passes), cache the tokenized doc, pin the weight hash (`models/*/SOURCE.txt`), log margins to monitor drift.

## Layout

```
extractor/   weights.py tokenizer.py model.py qa.py dates.py entity.py pipeline.py __main__.py   (numpy + stdlib only)
eval/        run_eval.py metrics.py baseline.py prompt_search.py
scripts/     fetch_model.py (setup)  check_parity.py (dev, needs torch)
tests/  data/labels.csv  models/<name>/  (weights, not committed)
```
