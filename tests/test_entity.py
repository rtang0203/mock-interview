from extractor.entity import refine_entity


def refine(text, span):
    a = text.index(span)
    s, e = refine_entity(text, a, a + len(span))
    return text[s:e]


def test_extends_over_legal_suffix():
    t = "among X, JPMORGAN CHASE BANK, N.A., as Administrative Agent"
    assert refine(t, "JPMORGAN CHASE BANK") == "JPMORGAN CHASE BANK, N.A."
    t = "and PNC BANK, NATIONAL ASSOCIATION, as Administrative Agent"
    assert refine(t, "PNC BANK") == "PNC BANK, NATIONAL ASSOCIATION"


def test_does_not_swallow_words_that_merely_start_like_a_suffix():
    t = "COMPANY Incorporated Holdings"
    assert refine(t, "COMPANY") == "COMPANY"


def test_restores_capitalised_article_only():
    assert refine("among THE BOEING COMPANY for itself", "BOEING COMPANY") == "THE BOEING COMPANY"
    assert refine("and the purchaser identified", "purchaser identified") == "purchaser identified"


def test_cuts_descriptor():
    t = "TSCAN THERAPEUTICS, INC. , a Delaware corporation (“ Borrower ”)"
    assert refine(t, "TSCAN THERAPEUTICS, INC. , a Delaware corporation") == "TSCAN THERAPEUTICS, INC."
