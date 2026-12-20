# extractly

Structured extraction from documents with an LLM, where every value comes with the quote it was
read from and every quote is checked against the document. Values that fail the check never reach
your record, and `extractly eval` scores the rest field by field against labelled examples.

```python
from datetime import date
from typing import Literal
from pydantic import BaseModel
from extractly import OpenAICompatible, extract


class Invoice(BaseModel):
    invoice_number: str
    issue_date: date
    due_date: date | None = None
    total: float
    currency: Literal["USD", "EUR", "GBP", "PKR"]


result = await extract(text, Invoice, OpenAICompatible("gpt-5-mini"))
result.record  # Invoice with grounded values only, or None if a required one failed
result.ungrounded  # {"due_date": "date is not in the quote"}
result.fields  # every value, its quote, and why it was rejected
```

## How a value is checked

The model returns `{"value": ..., "quote": ...}` for each field. After case, spacing, curly quotes
and dashes are normalized:

| Field type | Passes when |
| --- | --- |
| any | the quote appears in the document |
| `str` | the value appears in the quote |
| `int`, `float`, `Decimal` | a number written in the quote equals it exactly (`1547.2` matches "£1,547.20" and "1.547,20 €"; a hyphen after a letter or digit, as in "10-20" or "INV-2024", is not a minus sign) |
| `date` | the quote has the day as a number and the month as a number or name, and any year it writes is the value's year |
| `bool`, `Enum`, `Literal` | the quote is real; the category need not be spelled out |

A reply that is not valid JSON, fails pydantic validation, or has quotes that fail is sent back to
the model with the exact problems, up to `max_attempts` (3). What still fails after the last
attempt is kept in `fields` for review and left out of `record`.

This catches invented values and values the model worked out, such as a due date computed from
"Net 15". It does not catch a correct quote assigned to the wrong field; the evaluation below does.

## Command line

```bash
export OPENAI_API_KEY=...            # any OpenAI-compatible endpoint: --base-url or OPENAI_BASE_URL
extractly run examples/invoice.py:Invoice examples/invoices/*.txt > predictions.jsonl
extractly eval predictions.jsonl examples/gold.jsonl --min-f1 0.9
```

`run` writes one JSON line per file as it finishes (a file it cannot read gets an error line) and a
summary to stderr. `eval` reports each field, counting ungrounded values as not predicted, and exits
1 under `--min-f1`, so a prompt or model change can be gated in CI. On
[examples/predictions.sample.jsonl](examples/predictions.sample.jsonl), a scripted run in which one
of the three requests failed:

```
field           correct  wrong  missed  spurious  precision  recall     f1
currency              2      0       1         0       1.00    0.67   0.80
due_date              1      0       0         0       1.00    1.00   1.00
invoice_number        2      0       1         0       1.00    0.67   0.80
issue_date            2      0       1         0       1.00    0.67   0.80
po_number             1      0       0         0       1.00    1.00   1.00
total                 2      0       1         0       1.00    0.67   0.80
vendor                2      0       1         0       1.00    0.67   0.80
overall              12      0       5         0       1.00    0.71   0.83
```

## Scope

Records are flat: strings, numbers, booleans, dates, enums, and optionals of those. Each document
goes to the model in one request, so documents must fit its context. PDFs need converting to text
first (`pdftotext -layout`). The reasons are in [docs/decisions.md](docs/decisions.md).

## Development

```bash
uv sync
uv run pytest          # full line coverage, warnings are errors
uv run ruff check . && uv run ruff format --check .
uv run mypy            # strict
```

## License

MIT
