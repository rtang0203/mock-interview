"""BERT WordPiece tokenizer with character offsets (numpy-free, stdlib only).

Mirrors Hugging Face BertTokenizer (basic tokenization + WordPiece) so ids match
the reference; additionally returns, per token, the [start, end) span in the
original text so answers can be cut from the source verbatim.
"""
import unicodedata
from dataclasses import dataclass


def _is_whitespace(ch: str) -> bool:
    return ch in " \t\n\r" or unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in "\t\n\r":
        return False
    return unicodedata.category(ch).startswith("C")


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F
    )


@dataclass
class Window:
    """One model input: [CLS] question [SEP] context-slice [SEP]."""

    ids: list[int]
    type_ids: list[int]
    ctx_start: int  # index in ids where context tokens begin
    offsets: list[tuple[int, int]]  # char span (in the original context) per context token


class WordPieceTokenizer:
    def __init__(self, vocab_path, lower: bool = True, max_chars_per_word: int = 100):
        with open(vocab_path, encoding="utf-8") as f:
            self.vocab = {line.rstrip("\n"): i for i, line in enumerate(f)}
        self.lower = lower
        self.max_chars = max_chars_per_word
        self.unk, self.cls, self.sep = (self.vocab[t] for t in ("[UNK]", "[CLS]", "[SEP]"))

    # -- basic tokenization ------------------------------------------------
    def _norm(self, ch: str) -> str:
        if self.lower:
            ch = ch.lower()
            ch = unicodedata.normalize("NFD", ch)
            ch = "".join(c for c in ch if unicodedata.category(c) != "Mn")
        return ch

    def _words(self, text: str):
        """Yield (normalized_word, orig_index_per_char) for each basic token."""
        chars: list[str] = []
        idx: list[int] = []
        for i, ch in enumerate(text):
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            if _is_whitespace(ch):
                if chars:
                    yield "".join(chars), idx
                    chars, idx = [], []
                continue
            n = self._norm(ch)
            if not n:
                continue
            if _is_cjk(cp) or _is_punct(n[0]):
                if chars:
                    yield "".join(chars), idx
                    chars, idx = [], []
                yield n, [i] * len(n)
                continue
            chars.extend(n)
            idx.extend([i] * len(n))
        if chars:
            yield "".join(chars), idx

    def _wordpiece(self, word: str, idx: list[int]):
        if len(word) > self.max_chars:
            return [(self.unk, idx[0], idx[-1] + 1)]
        out, start = [], 0
        while start < len(word):
            end, cur = len(word), None
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.vocab:
                    cur = self.vocab[sub]
                    break
                end -= 1
            if cur is None:
                return [(self.unk, idx[0], idx[-1] + 1)]
            out.append((cur, idx[start], idx[end - 1] + 1))
            start = end
        return out

    def tokenize(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """-> (token ids, char offsets) for `text`, no special tokens."""
        ids, offs = [], []
        for word, idx in self._words(text):
            for tid, s, e in self._wordpiece(word, idx):
                ids.append(tid)
                offs.append((s, e))
        return ids, offs

    # -- model inputs ---------------------------------------------------------
    def windows(self, q_ids, ctx_ids, ctx_offs, max_len: int = 512, stride: int = 128) -> list[Window]:
        """Split the context into overlapping windows that each fit `max_len`.

        `stride` is the token overlap between consecutive windows, so a span
        shorter than `stride` always lies fully inside at least one window.
        """
        q_ids = q_ids[:64]
        room = max_len - len(q_ids) - 3
        step = max(room - stride, 1)
        out, start = [], 0
        while True:
            end = min(start + room, len(ctx_ids))
            ids = [self.cls, *q_ids, self.sep, *ctx_ids[start:end], self.sep]
            type_ids = [0] * (len(q_ids) + 2) + [1] * (end - start + 1)
            out.append(Window(ids, type_ids, len(q_ids) + 2, ctx_offs[start:end]))
            if end >= len(ctx_ids):
                return out
            start += step
