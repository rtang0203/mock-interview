"""Extractive question answering with an explicit no-answer score (SQuAD 2.0 style)."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import QAEncoder
from .tokenizer import WordPieceTokenizer


@dataclass
class Answer:
    text: str | None  # verbatim slice of the source, None if no span was found at all
    start: int  # char offsets in the source
    end: int
    span_score: float  # start_logit + end_logit of the best span
    null_score: float  # start_logit[CLS] + end_logit[CLS] (lowest across windows)

    @property
    def margin(self) -> float:
        """span_score - null_score. > 0 means the model prefers an answer over 'no answer'."""
        return self.span_score - self.null_score


class Document:
    """Context tokenized once; reused for every question asked about it."""

    def __init__(self, text: str, tokenizer: WordPieceTokenizer):
        self.text = text
        self.ids, self.offsets = tokenizer.tokenize(text)


class QAModel:
    def __init__(self, model_dir, max_len: int = 512, stride: int = 128, max_answer_tokens: int = 48):
        model_dir = Path(model_dir)
        self.tokenizer = WordPieceTokenizer(model_dir / "vocab.txt")
        self.encoder = QAEncoder(model_dir)
        self.max_len, self.stride, self.max_answer_tokens = max_len, stride, max_answer_tokens

    def document(self, text: str) -> Document:
        return Document(text, self.tokenizer)

    def ask(self, question: str, doc: Document) -> Answer:
        q_ids, _ = self.tokenizer.tokenize(question)
        best = Answer(None, 0, 0, -np.inf, np.inf)
        for win in self.tokenizer.windows(q_ids, doc.ids, doc.offsets, self.max_len, self.stride):
            if not win.offsets:
                continue
            lg = self.encoder.logits(np.asarray(win.ids), np.asarray(win.type_ids))
            null = float(lg[0, 0] + lg[0, 1])
            n_ctx = len(win.offsets)
            s = lg[win.ctx_start : win.ctx_start + n_ctx, 0]
            e = lg[win.ctx_start : win.ctx_start + n_ctx, 1]
            # score[i, j] = start_i + end_j for spans i <= j < i + max_answer_tokens
            score = s[:, None] + e[None, :]
            band = np.triu(np.ones((n_ctx, n_ctx), bool)) & ~np.triu(np.ones((n_ctx, n_ctx), bool), self.max_answer_tokens)
            score = np.where(band, score, -np.inf)
            i, j = np.unravel_index(int(score.argmax()), score.shape)
            if score[i, j] > best.span_score:
                a, b = win.offsets[i][0], win.offsets[j][1]
                best = Answer(doc.text[a:b], a, b, float(score[i, j]), best.null_score)
            best.null_score = min(best.null_score, null)
        return best
