import pytest

from extractor.dates import parse_date


@pytest.mark.parametrize(
    "phrase,iso",
    [
        ("October 9, 2025", "2025-10-09"),
        ("as of March 7, 2025", "2025-03-07"),
        ("DATED AS OF OCTOBER 28, 2022", "2022-10-28"),
        ("Sept. 5th, 2019", "2019-09-05"),
        ("28th day of May, 2023", "2023-05-28"),
        ("9 October 2025", "2025-10-09"),
        ("03/17/2025", "2025-03-17"),
        ("25/12/2024", "2024-12-25"),  # first number can't be a month -> day-first
        ("2025-10-09", "2025-10-09"),
    ],
)
def test_parses(phrase, iso):
    assert parse_date(phrase) == iso


@pytest.mark.parametrize(
    "phrase",
    [
        "___ May 2023",  # day left blank in the source
        "the Effective Date",
        "February 30, 2024",  # impossible date
        "May 2023",  # no day
        "Date 1",
        "",
    ],
)
def test_rejects_incomplete_or_invalid(phrase):
    assert parse_date(phrase) is None
