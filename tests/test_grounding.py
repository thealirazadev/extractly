from datetime import date
from decimal import Decimal
from enum import Enum

import pytest

from extractly import check, normalize

SOURCE = normalize(
    "Invoice No: NW-2026-0418\nDate of issue: 2 November 2026\n"
    "Total  £1,547.20\nIt’s due “on receipt”."
)


class Color(Enum):
    RED = "red"


def test_normalize_folds_case_space_quotes_and_dashes() -> None:
    assert normalize("  It’s\n\tA “Test” – OK ") == 'it\'s a "test" - ok'


def test_strings_must_be_in_a_quote_that_is_in_the_document() -> None:
    assert check("NW-2026-0418", "Invoice No:  NW-2026-0418", SOURCE) is None
    assert check("NW-2026-0418", "Invoice number NW-2026-0418", SOURCE) == (
        "quote is not in the document"
    )
    assert check("NW-2026-0419", "Invoice No: NW-2026-0418", SOURCE) == (
        "value is not in the quote"
    )
    assert check("due on receipt", 'It\'s due "on receipt"', SOURCE) == (
        "value is not in the quote"
    )


def test_numbers_match_numbers_written_in_the_quote() -> None:
    assert check(1547.2, "Total £1,547.20", SOURCE) is None
    assert check(1547, "Total £1,547.20", SOURCE) == "value is not in the quote"


@pytest.mark.parametrize(
    ("value", "quote"),
    [
        (1547.2, "Gesamt 1.547,20 €"),
        (1547.2, "Total CHF 1'547.20"),
        (1.5, "Rabatt 1,5 %"),
        (1547, "1.547 Stück"),
        (1.547, "1.547 kg"),
        (-30.0, "Credit -30,00"),
        (1234567.5, "Total 1,234,567.50"),
    ],
)
def test_numbers_are_read_in_either_grouping_convention(value: float, quote: str) -> None:
    assert check(value, quote, normalize(quote)) is None


@pytest.mark.parametrize(
    ("value", "quote"),
    [(15, "Rabatt 1,5 %"), (1547.2, "Total 15,47.20"), (12, "Ref 1.2.3")],
)
def test_a_separator_is_never_just_dropped(value: float, quote: str) -> None:
    assert check(value, quote, normalize(quote)) == "value is not in the quote"


def test_dates_need_their_day_and_month_in_the_quote() -> None:
    source = normalize("Issued 2 November 2026, due 20-11-2026. Net 15. Dated 2026-11-02.")
    assert check(date(2026, 11, 2), "Issued 2 November 2026", source) is None
    assert check(date(2026, 11, 20), "due 20-11-2026", source) is None
    assert check(date(2026, 11, 2), "2026-11-02", source) is None
    assert check(date(2026, 11, 17), "Net 15", source) == "date is not in the quote"
    assert check(date(2026, 12, 2), "Issued 2 November 2026", source) == (
        "date is not in the quote"
    )


def test_decimals_are_checked_as_numbers() -> None:
    assert check(Decimal("1547.20"), "Total £1,547.20", SOURCE) is None
    assert check(Decimal("1547.2"), "Gesamt 1.547,20 €", normalize("Gesamt 1.547,20 €")) is None
    assert check(Decimal("1547"), "Total £1,547.20", SOURCE) == "value is not in the quote"


def test_a_year_the_quote_writes_must_be_the_dates_year() -> None:
    source = normalize("Issued 2 November 2026 under order 4471. Due Nov 15. Paid 02/12/26.")
    assert check(date(2025, 11, 2), "Issued 2 November 2026", source) == (
        "date is not in the quote"
    )
    assert check(date(2026, 11, 2), "Issued 2 November 2026 under order 4471", source) is None
    # With no year written, the day and month are all there is to check.
    assert check(date(2027, 11, 15), "Due Nov 15", source) is None
    assert check(date(2026, 12, 2), "Paid 02/12/26", source) is None


@pytest.mark.parametrize(
    ("value", "quote"),
    [
        (date(2026, 12, 4), "Decision on 4/3"),
        (date(2026, 3, 4), "Summary of 4 items"),
        (date(2026, 6, 12), "Junior staff start on the 12th"),
        (date(2026, 8, 9), "Augmented on 9 April"),
    ],
)
def test_a_month_name_must_be_a_whole_word(value: date, quote: str) -> None:
    assert check(value, quote, normalize(quote)) == "date is not in the quote"


@pytest.mark.parametrize(
    ("value", "quote"),
    [
        (date(2026, 9, 4), "Sept. 4, 2026"),
        (date(2026, 9, 4), "4 Sep 2026"),
        (date(2026, 1, 31), "due January 31st"),
        (date(2026, 5, 1), "1 May 2026"),
    ],
)
def test_month_names_and_abbreviations_still_count(value: date, quote: str) -> None:
    assert check(value, quote, normalize(quote)) is None


def test_booleans_and_categories_only_need_a_real_quote() -> None:
    assert check(True, "on receipt", SOURCE) is None
    assert check(Color.RED, "Total", SOURCE) is None
    assert check("GBP", "Total £1,547.20", SOURCE, categorical=True) is None
    assert check(date(2026, 11, 2), "Issued 2 Nov", SOURCE) == "quote is not in the document"


def test_empty_values_pass_and_values_without_quotes_fail() -> None:
    assert check(None, None, SOURCE) is None
    assert check("x", None, SOURCE) == "no quote given"
    assert check("x", "  ", SOURCE) == "no quote given"


def test_long_integers_are_compared_exactly() -> None:
    # Both numbers round to the same float (2**53), so a float comparison passed the wrong one.
    quote = "Account 9007199254740992"
    source = normalize(quote)
    assert check(9007199254740992, quote, source) is None
    assert check(9007199254740993, quote, source) == "value is not in the quote"


def test_a_number_too_large_for_a_float_is_not_an_error() -> None:
    huge = 10**400
    quote = f"Serial {huge}"
    assert check(huge, quote, normalize(quote)) is None
    assert check(huge + 1, quote, normalize(quote)) == "value is not in the quote"
    assert check(float("inf"), quote, normalize(quote)) == "value is not in the quote"


def test_a_hyphen_after_a_digit_or_letter_is_not_a_minus_sign() -> None:
    quote = "Pages 10-20, ref INV-2024, discount -5, balance −12.50"
    source = normalize(quote)
    assert check(20, quote, source) is None
    assert check(2024, quote, source) is None
    assert check(-5, quote, source) is None
    assert check(Decimal("-12.50"), quote, source) is None
    assert check(-20, quote, source) == "value is not in the quote"
