"""Score predictions against labelled records, field by field."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from extractly.grounding import normalize


@dataclass
class FieldScore:
    correct: int = 0
    wrong: int = 0
    missed: int = 0
    spurious: int = 0

    @property
    def precision(self) -> float:
        return _ratio(self.correct, self.correct + self.wrong + self.spurious)

    @property
    def recall(self) -> float:
        return _ratio(self.correct, self.correct + self.wrong + self.missed)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return _ratio(2 * p * r, p + r)

    def add(self, other: FieldScore) -> None:
        self.correct += other.correct
        self.wrong += other.wrong
        self.missed += other.missed
        self.spurious += other.spurious


def score(
    predictions: dict[str, dict[str, Any]], gold: dict[str, dict[str, Any]]
) -> dict[str, FieldScore]:
    """Compare each labelled document's fields with the prediction for the same id.

    A wrong value counts against both precision and recall: the right value was missed and a
    wrong one was reported. A labelled document with no prediction misses all its values.
    """
    scores: dict[str, FieldScore] = defaultdict(FieldScore)
    for doc_id, expected in gold.items():
        predicted = predictions.get(doc_id, {})
        for name in expected.keys() | predicted.keys():
            want, got = expected.get(name), predicted.get(name)
            if want is None and got is None:
                continue
            s = scores[name]
            if want is None:
                s.spurious += 1
            elif got is None:
                s.missed += 1
            elif same(want, got):
                s.correct += 1
            else:
                s.wrong += 1
    return dict(sorted(scores.items()))


def total(scores: Iterable[FieldScore]) -> FieldScore:
    overall = FieldScore()
    for s in scores:
        overall.add(s)
    return overall


def same(want: Any, got: Any) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return want is got
    # A Decimal field is written to JSON as a string ("1547.20"), so a number on one side is
    # compared with a plain decimal string on the other as numbers.
    if isinstance(want, int | float) or isinstance(got, int | float):
        a, b = _number(want), _number(got)
        if a is not None and b is not None:
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return normalize(str(want)) == normalize(str(got))


def _number(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    return float(number) if number.is_finite() else None


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0
