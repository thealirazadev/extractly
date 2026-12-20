"""Check that an extracted value is backed by a verbatim quote from the source text.

A model asked for a value can produce a plausible one that is not in the document. Asking it for
the quote it read the value from turns that into something a program can check: the quote must
appear in the source, and the value must appear in the quote.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any

_PUNCTUATION = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u2212": "-"}
)
_SPACE = re.compile(r"\s+")
# A hyphen is a minus sign only when it does not follow a letter or digit, so "10-20" is 10 and
# 20, and "INV-2024" holds 2024, not -20 and -2024.
_NUMBER = re.compile(r"(?:(?<!\w)-)?(?:\d[\d.,']*\d|\d)")
# The two ways a number is grouped: "1,547.20" (and Swiss "1'547.20") or "1.547,20".
_GROUPED = (
    (re.compile(r"\d{1,3}(?:[,']\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"), ",'", "."),
    (re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?"), ".", ","),
)


def normalize(text: str) -> str:
    """Fold the differences a faithful quote may still have: case, spacing, curly quotes, dashes.

    PDF text often breaks a line in the middle of a sentence, and models often straighten quote
    marks when they copy, so neither should make a real quote fail.
    """
    text = unicodedata.normalize("NFKC", text).translate(_PUNCTUATION)
    return _SPACE.sub(" ", text).strip().casefold()


def check(value: Any, quote: str | None, source: str, categorical: bool = False) -> str | None:
    """Return why the value is not grounded, or None if it is.

    `source` must already be normalized. Strings must appear in the quote, numbers (int, float or
    Decimal) must equal a number written in it, and dates need their day and month in it, as a
    number or a month name, and their year if the quote writes one.
    Booleans and categorical values (enums and literals) only need a real quote, since a document
    can say "yes" or "$" in too many ways to match.
    """
    if value is None:
        return None
    if not quote or not quote.strip():
        return "no quote given"
    quoted = normalize(quote)
    if quoted not in source:
        return "quote is not in the document"
    if categorical or isinstance(value, bool | Enum):
        return None
    if isinstance(value, date):
        return None if _has_date(value, quoted) else "date is not in the quote"
    if isinstance(value, int | float | Decimal):
        number = _decimal(value)
        found = number is not None and number in _numbers(quoted)
        return None if found else "value is not in the quote"
    return None if normalize(str(value)) in quoted else "value is not in the quote"


def _decimal(value: int | float | Decimal) -> Decimal | None:
    """The value as an exact decimal, or None if it is not a finite number.

    Floats go through their shortest repr, so 1547.2 is 1547.2 and not its binary expansion.
    Numbers are compared as decimals rather than floats because a float cannot hold every long
    integer (9007199254740993 would match 9007199254740992) or any integer past about 1e308.
    """
    number = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    return number if number.is_finite() else None


def _numbers(quoted: str) -> set[Decimal]:
    """Every value a number in the quote can be read as, in either grouping convention.

    "1.547" is 1.547 or 1547, so both count; "1,5" is only 1.5, because a comma that does not
    group three digits can only be a decimal comma.
    """
    found: set[Decimal] = set()
    for token in _NUMBER.findall(quoted):
        sign, digits = ("-", token[1:]) if token.startswith("-") else ("", token)
        for pattern, grouping, decimal in _GROUPED:
            if pattern.fullmatch(digits):
                plain = digits.translate(str.maketrans("", "", grouping)).replace(decimal, ".")
                found.add(Decimal(sign + plain))
    return found


_MONTH_NAMES = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
# A month counts when its full name or its three-letter abbreviation (or "sept") is a whole word,
# so "mar" in "summary" or "dec" in "decision" is not read as a month.
_MONTH_WORDS = {name: n for n, full in enumerate(_MONTH_NAMES, 1) for name in (full, full[:3])}
_MONTH_WORDS["sept"] = 9
_MONTH = re.compile(r"\b(" + "|".join(sorted(_MONTH_WORDS, key=len, reverse=True)) + r")\b")


def _has_date(value: date, quoted: str) -> bool:
    """The day must be written as a number and the month as a number or a name, and a year the
    quote writes must be the value's year.

    This catches a date the model worked out ("Net 15" turned into a due date) or moved to another
    year without trying to parse every way a date can be written. A quote with no year ("Nov 15")
    passes on its day and month.
    """
    digits = re.findall(r"\d+", quoted)
    numbers = {int(n) for n in digits}
    years = {int(n) for n in digits if len(n) == 4 and 1900 <= int(n) <= 2099}
    if years and value.year not in years:
        return False
    months = {_MONTH_WORDS[word] for word in _MONTH.findall(quoted)}
    month = value.month in numbers or value.month in months
    return value.day in numbers and month
