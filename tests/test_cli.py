from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from extractly import cli
from tests.conftest import reply

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _handler(request: httpx.Request) -> httpx.Response:
    prompt = json.loads(request.content)["messages"][1]["content"]
    if "Kaghan" in prompt:
        return httpx.Response(503, text="overloaded")
    if "NORTHWIND" in prompt:
        content = reply(
            invoice_number=("NW-2026-0418", "Invoice No: NW-2026-0418"),
            vendor=("Northwind Hosting Ltd", "NORTHWIND HOSTING LTD"),
            issue_date=("2026-11-02", "Date of issue: 2 November 2026"),
            due_date=("2026-12-02", "Payment due: 2 December 2026"),
            total=(547.2, "Total  £547.20"),
            currency=("GBP", "£547.20"),
            po_number=("PO-77812", "Your PO: PO-77812"),
        )
    else:
        content = reply(
            invoice_number=("LA-10293", "Invoice #LA-10293"),
            vendor=("Lumen Analytics Inc.", "Lumen Analytics Inc."),
            issue_date=("2026-11-15", "issued Nov 15, 2026"),
            due_date=("2026-11-30", "Net 15"),
            total=(878.0, "Amount due: $878.00 (USD)"),
            currency=("USD", "(USD)"),
        )
    usage = {"prompt_tokens": 500, "completion_tokens": 100}
    return httpx.Response(
        200, json={"choices": [{"message": {"content": content}}], "usage": usage}
    )


def test_run_then_eval_against_the_labelled_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = cli.OpenAICompatible
    monkeypatch.setattr(
        cli,
        "OpenAICompatible",
        lambda *args: real(*args, transport=httpx.MockTransport(_handler)),
    )
    monkeypatch.chdir(EXAMPLES.parent)
    files = sorted(str(p.relative_to(EXAMPLES.parent)) for p in (EXAMPLES / "invoices").iterdir())

    assert cli.main(["run", "examples/invoice.py:Invoice", *files, "--attempts", "1"]) == 0
    out = capsys.readouterr()
    rows: list[dict[str, Any]] = [json.loads(line) for line in out.out.splitlines()]
    assert out.err.strip() == (
        "extractly: 3 files, 1 without a record, 1 ungrounded values, 1,200 tokens"
    )
    by_id = {row["id"]: row for row in rows}
    assert by_id["examples/invoices/kaghan.txt"] == {
        "id": "examples/invoices/kaghan.txt",
        "error": "HTTP 503: overloaded",
    }
    lumen = by_id["examples/invoices/lumen.txt"]
    assert lumen["record"]["due_date"] is None
    assert lumen["fields"]["due_date"]["problem"] == "date is not in the quote"

    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(out.out)
    assert cli.main(["eval", str(predictions), "examples/gold.jsonl", "--min-f1", "0.9"]) == 1
    report = capsys.readouterr()
    assert (
        "overall              12      0       5         0       1.00    0.71   0.83" in report.out
    )
    assert "F1 0.83 is below 0.90" in report.err
    assert cli.main(["eval", str(predictions), "examples/gold.jsonl"]) == 0


def test_schemas_load_from_files_and_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(EXAMPLES.parent)
    assert cli.load_schema("examples/invoice.py:Invoice").__name__ == "Invoice"
    assert cli.load_schema("tests.test_extract:Invoice").__name__ == "Invoice"


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("Invoice", "schema must look like file.py:Class"),
        ("examples/invoice.py:Nope", "is not a pydantic model"),
        ("missing.py:X", "cannot load missing.py"),
    ],
)
def test_bad_schema_specs_exit_with_a_message(
    spec: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(EXAMPLES.parent)
    with pytest.raises(SystemExit, match=message):
        cli.load_schema(spec)


def test_an_unreadable_file_is_one_error_line_not_a_failed_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = cli.OpenAICompatible
    monkeypatch.setattr(
        cli,
        "OpenAICompatible",
        lambda *args: real(*args, transport=httpx.MockTransport(_handler)),
    )
    scan = tmp_path / "scan.pdf"
    scan.write_bytes(b"%PDF-1.7\n\xff\xfe\x00")
    files = [str(EXAMPLES / "invoices" / "lumen.txt"), str(scan), str(tmp_path / "missing.txt")]

    assert cli.main(["run", f"{EXAMPLES / 'invoice.py'}:Invoice", *files, "--attempts", "1"]) == 0
    out = capsys.readouterr()
    by_id = {row["id"]: row for row in map(json.loads, out.out.splitlines())}
    assert by_id[files[0]]["record"]["invoice_number"] == "LA-10293"
    assert by_id[str(scan)]["error"].startswith("could not read the file as UTF-8 text")
    assert by_id[files[2]]["error"].startswith("could not read the file")
    assert out.err.startswith("extractly: 3 files, 2 without a record")


@pytest.mark.parametrize("option", ["--concurrency", "--attempts"])
@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_concurrency_and_attempts_must_be_positive(
    option: str, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # --concurrency 0 used to wait forever on a semaphore no file could acquire.
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["run", "examples/invoice.py:Invoice", "a.txt", option, value])
    assert exit_info.value.code == 2
    assert "must be a whole number of at least 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("gold", "message"),
    [
        (None, "cannot read"),
        ('{"id": "a", "fields": {}}\nnot json\n', r"gold.jsonl:2: not valid JSON"),
        ('["a"]\n', r"gold.jsonl:1: expected an object with an 'id'"),
        ('{"id": "a"}\n', "a has no 'fields' object"),
    ],
)
def test_eval_reports_a_bad_file_without_a_traceback(
    gold: str | None, message: str, tmp_path: Path
) -> None:
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text('{"id": "a", "fields": {}}\n', encoding="utf-8")
    gold_path = tmp_path / "gold.jsonl"
    if gold is not None:
        gold_path.write_text(gold, encoding="utf-8")

    with pytest.raises(SystemExit, match=message):
        cli.main(["eval", str(predictions), str(gold_path)])


@pytest.mark.parametrize(
    ("prediction", "message"),
    [
        ('{"id": "a", "fields": {"total": 5}}\n', "field 'total' must be an object"),
        ('{"id": "a", "fields": [1]}\n', "a has a 'fields' that is not an object"),
    ],
)
def test_eval_reports_a_malformed_prediction_without_a_traceback(
    prediction: str, message: str, tmp_path: Path
) -> None:
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(prediction, encoding="utf-8")
    gold = tmp_path / "gold.jsonl"
    gold.write_text('{"id": "a", "fields": {"total": 5}}\n', encoding="utf-8")

    with pytest.raises(SystemExit, match=message):
        cli.main(["eval", str(predictions), str(gold)])


def test_eval_accepts_predictions_without_a_problem_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text('{"id": "a", "fields": {"total": {"value": 5}}}\n', encoding="utf-8")
    gold = tmp_path / "gold.jsonl"
    gold.write_text('{"id": "a", "fields": {"total": 5}}\n', encoding="utf-8")

    assert cli.main(["eval", str(predictions), str(gold), "--min-f1", "1"]) == 0
    assert "overall" in capsys.readouterr().out


def test_a_schema_file_with_postponed_annotations_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema_file = tmp_path / "json.py"  # a name that must not replace the real module
    schema_file.write_text(
        "from __future__ import annotations\n"
        "from datetime import date\n"
        "from enum import Enum\n"
        "from pydantic import BaseModel\n\n\n"
        "class Currency(Enum):\n"
        "    USD = 'USD'\n\n\n"
        "class Invoice(BaseModel):\n"
        "    number: str\n"
        "    issued: date\n"
        "    currency: Currency | None = None\n",
        encoding="utf-8",
    )
    monkeypatch.delitem(sys.modules, "_extractly_schema_json", raising=False)

    schema = cli.load_schema(f"{schema_file}:Invoice")

    record = schema.model_validate({"number": "7", "issued": "2026-11-02", "currency": "USD"})
    assert record.model_dump(mode="json")["currency"] == "USD"
    assert sys.modules["json"] is json
    monkeypatch.delitem(sys.modules, "_extractly_schema_json")


def test_a_schema_file_that_fails_to_import_leaves_no_module_behind(tmp_path: Path) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("raise RuntimeError('typo in the schema file')\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="typo"):
        cli.load_schema(f"{broken}:Invoice")
    assert "_extractly_schema_broken" not in sys.modules
