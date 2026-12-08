from extractly.evaluate import FieldScore, same, score, total


def test_counts_each_kind_of_outcome_per_field() -> None:
    gold = {
        "a": {"total": 10.0, "po": "PO-1", "due": None},
        "b": {"total": 20.0, "po": None, "due": "2026-12-01"},
        "c": {"total": 5.0, "po": "PO-3"},
    }
    predictions = {
        "a": {"total": 10, "po": "po-1", "due": "2026-12-02"},
        "b": {"total": 21.0, "po": "PO-2", "due": None},
    }

    scores = score(predictions, gold)

    assert scores == {
        "due": FieldScore(missed=1, spurious=1),
        "po": FieldScore(correct=1, missed=1, spurious=1),
        "total": FieldScore(correct=1, wrong=1, missed=1),
    }
    t = scores["total"]
    assert (round(t.precision, 2), round(t.recall, 2), round(t.f1, 2)) == (0.5, 0.33, 0.4)
    overall = total(scores.values())
    assert (overall.correct, overall.wrong, overall.missed, overall.spurious) == (2, 1, 3, 2)


def test_empty_scores_are_zero_not_errors() -> None:
    assert FieldScore().f1 == 0.0
    assert score({}, {"a": {"x": None}}) == {}


def test_values_compare_by_type() -> None:
    assert same(True, True) and not same(True, 1) and not same(1, True)
    assert same(0.1 + 0.2, 0.3)
    assert same("Lumen Analytics  Inc.", "lumen analytics inc.")
    assert same("2026-11-02", "2026-11-02") and not same(388020, "388,020")


def test_a_decimal_written_as_a_string_compares_as_a_number() -> None:
    # Decimal fields reach the predictions file as strings, the way pydantic writes them to JSON.
    assert same(1547.2, "1547.20") and same("1547.20", 1547.2) and same(30, "30.00")
    assert not same(1547, "1547.20") and not same(True, "1")


def test_long_numbers_must_match_exactly() -> None:
    assert same(1234567890123, 1234567890123)
    assert not same(1234567890123, 1234567890124)
    assert not same(9007199254740993, 9007199254740992)
    assert same(10**400, str(10**400))
    assert same(1547.2, "1547.20")
    assert same(0.1, "0.1")
    assert not same(12345678.91, 12345678.92)
