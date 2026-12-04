"""Dev-only: prove the numpy implementation matches the Hugging Face reference.

Needs torch + transformers (NOT required by the extractor). Run with an
interpreter that has them:

    /tmp/refvenv/bin/python scripts/check_parity.py minilm electra
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from extractor.pipeline import FIELDS  # noqa: E402
from extractor.qa import QAModel  # noqa: E402

texts = {}
for r in csv.DictReader(open(ROOT / "data/labels.csv", encoding="utf-8")):
    texts[r["doc_id"]] = r["text"]
# plus unicode / odd-input cases the tokenizer must survive
texts["unicode"] = "Crédit Agricole — “Müller” Straße 12 北京 İstanbul ═══ naïve\u00a0space\ttab  END"

for name in sys.argv[1:] or ["minilm"]:
    d = ROOT / "models" / name
    ref_tok = AutoTokenizer.from_pretrained(d)
    ref = AutoModelForQuestionAnswering.from_pretrained(d).eval()
    qa = QAModel(d)
    worst_logit = 0.0
    tok_mismatch = 0
    for doc_id, text in texts.items():
        doc = qa.document(text)
        ref_ids = ref_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if ref_ids["input_ids"] != doc.ids or [tuple(o) for o in ref_ids["offset_mapping"]] != doc.offsets:
            tok_mismatch += 1
            print(f"  TOKEN MISMATCH {doc_id}")
        for spec in FIELDS.values():
            q_ids, _ = qa.tokenizer.tokenize(spec.question)
            win = qa.tokenizer.windows(q_ids, doc.ids, doc.offsets)[0]
            ours = qa.encoder.logits(np.asarray(win.ids), np.asarray(win.type_ids))
            enc = ref_tok(spec.question, text, truncation="only_second", max_length=512, return_tensors="pt")
            assert enc["input_ids"][0].tolist() == win.ids, (doc_id, "pair ids differ")
            with torch.no_grad():
                o = ref(**enc)
            theirs = torch.stack([o.start_logits[0], o.end_logits[0]], -1).numpy()
            worst_logit = max(worst_logit, float(np.abs(ours - theirs).max()))
    print(f"{name}: docs={len(texts)} token_mismatches={tok_mismatch} max|logit diff|={worst_logit:.2e}")
