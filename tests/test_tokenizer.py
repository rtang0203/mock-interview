import pytest

from extractor.tokenizer import WordPieceTokenizer


@pytest.fixture
def tok(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "bank", "of", "america", ",", "n", ".", "a", "##s", "caf", "##e"]
    p = tmp_path / "vocab.txt"
    p.write_text("\n".join(vocab) + "\n")
    return WordPieceTokenizer(p)


def test_offsets_slice_original_text_verbatim(tok):
    text = "BANK  of\tAmerica , N.A.\u00a0cafés \u0000x"
    ids, offs = tok.tokenize(text)
    pieces = [text[a:b] for a, b in offs]
    assert pieces[:5] == ["BANK", "of", "America", ",", "N"]
    assert "café" in pieces[-4] + pieces[-3] + pieces[-2]  # accent folded for lookup, offsets still point at the original
    assert all(0 <= a < b <= len(text) for a, b in offs)


def test_unknown_word_is_single_unk_spanning_the_word(tok):
    ids, offs = tok.tokenize("zzzz bank")
    assert ids[0] == tok.unk and offs[0] == (0, 4) and offs[1] == (5, 9)


def test_windows_cover_every_token_and_keep_short_spans_intact(tok):
    n, max_len, stride = 1000, 100, 20
    ctx = list(range(n))
    wins = tok.windows([4, 5], ctx, [(i, i + 1) for i in range(n)], max_len=max_len, stride=stride)
    assert all(len(w.ids) <= max_len for w in wins)
    covered = set()
    for w in wins:
        covered |= {o[0] for o in w.offsets}
    assert covered == set(range(n))
    # any span of <= stride tokens lies entirely in some window
    for a in range(0, n - stride, 7):
        span = set(range(a, a + stride))
        assert any(span <= {o[0] for o in w.offsets} for w in wins), a
