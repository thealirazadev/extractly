"""extractly run SCHEMA FILE... writes one JSON line per file; extractly eval scores them.

SCHEMA is `path/to/schemas.py:ClassName` or `package.module:ClassName`, a pydantic model with
scalar fields. The endpoint comes from --base-url / OPENAI_BASE_URL and the key from
OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from extractly.client import Model, ModelError, OpenAICompatible
from extractly.evaluate import FieldScore, score, total
from extractly.extract import extract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="extractly", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="extract a record from each file")
    run.add_argument("schema")
    run.add_argument("files", nargs="+", type=Path)
    run.add_argument("--model", default=os.environ.get("EXTRACTLY_MODEL", "gpt-5-mini"))
    run.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    run.add_argument("--attempts", type=_positive, default=3)
    run.add_argument("--concurrency", type=_positive, default=4)
    ev = commands.add_parser("eval", help="score predictions against labelled records")
    ev.add_argument("predictions", type=Path)
    ev.add_argument("gold", type=Path)
    ev.add_argument("--min-f1", type=float, help="exit 1 if overall F1 is below this")
    args = parser.parse_args(argv)

    if args.command == "eval":
        return _eval(args.predictions, args.gold, args.min_f1)
    schema = load_schema(args.schema)

    async def run_and_close() -> int:
        model = OpenAICompatible(
            args.model,
            args.base_url or "https://api.openai.com/v1",
            os.environ.get("OPENAI_API_KEY", ""),
        )
        try:
            return await _run(model, schema, args.files, args.attempts, args.concurrency)
        finally:
            await model.aclose()

    return asyncio.run(run_and_close())


async def _run(
    model: Model, schema: type[BaseModel], files: list[Path], attempts: int, concurrency: int
) -> int:
    limit = asyncio.Semaphore(concurrency)
    tokens = ungrounded = failed = 0

    async def one(path: Path) -> dict[str, Any]:
        nonlocal tokens, ungrounded, failed
        async with limit:
            try:
                text = path.read_text(encoding="utf-8")
                result = await extract(text, schema, model, max_attempts=attempts)
            except UnicodeDecodeError:
                failed += 1
                return {"id": str(path), "error": "could not read the file as UTF-8 text"}
            except OSError as exc:
                failed += 1
                return {"id": str(path), "error": f"could not read the file: {exc}"}
            except ModelError as exc:
                failed += 1
                return {"id": str(path), "error": str(exc)}
        tokens += result.input_tokens + result.output_tokens
        ungrounded += len(result.ungrounded)
        failed += result.record is None
        return {
            "id": str(path),
            "record": result.record.model_dump(mode="json") if result.record else None,
            "fields": to_jsonable_python(result.fields),
            "attempts": result.attempts,
            "error": result.error,
        }

    # A line is written as each file finishes, so an interrupted batch keeps what it paid for.
    for done in asyncio.as_completed([one(path) for path in files]):
        print(json.dumps(await done), flush=True)
    print(
        f"extractly: {len(files)} files, {failed} without a record, "
        f"{ungrounded} ungrounded values, {tokens:,} tokens",
        file=sys.stderr,
    )
    return 0


def _positive(raw: str) -> int:
    # --concurrency 0 would leave every file waiting on a semaphore none can acquire.
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of at least 1, got {raw!r}")
    return value


def load_schema(spec: str) -> type[BaseModel]:
    target, _, name = spec.rpartition(":")
    if not target or not name:
        raise SystemExit(f"extractly: schema must look like file.py:Class, got {spec!r}")
    if target.endswith(".py"):
        # Registered under a name of its own before it runs: pydantic resolves postponed
        # annotations (`from __future__ import annotations`) through sys.modules, and a file named
        # json.py or schemas.py must not replace a real module of that name.
        name_in_sys = f"_extractly_schema_{Path(target).stem}"
        loader = importlib.util.spec_from_file_location(name_in_sys, target)
        if not Path(target).is_file() or loader is None or loader.loader is None:
            raise SystemExit(f"extractly: cannot load {target}")
        module = importlib.util.module_from_spec(loader)
        sys.modules[name_in_sys] = module
        try:
            loader.loader.exec_module(module)
        except BaseException:
            del sys.modules[name_in_sys]
            raise
    else:
        module = importlib.import_module(target)
    schema = getattr(module, name, None)
    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        raise SystemExit(f"extractly: {spec} is not a pydantic model")
    return schema


def _eval(predictions_path: Path, gold_path: Path, min_f1: float | None) -> int:
    predictions = {row["id"]: _predicted(predictions_path, row) for row in _jsonl(predictions_path)}
    gold = {}
    for row in _jsonl(gold_path):
        if not isinstance(row.get("fields"), dict):
            raise SystemExit(f"extractly: {gold_path}: {row['id']} has no 'fields' object")
        gold[row["id"]] = row["fields"]
    scores = score(predictions, gold)
    overall = total(scores.values())
    rows = [*scores.items(), ("overall", overall)]
    width = max(len(name) for name, _ in rows)
    print(f"{'field':<{width}}  correct  wrong  missed  spurious  precision  recall     f1")
    for name, s in rows:
        print(f"{name:<{width}}  {_counts(s)}  {s.precision:9.2f}  {s.recall:6.2f}  {s.f1:5.2f}")
    if min_f1 is not None and overall.f1 < min_f1:
        print(f"extractly: F1 {overall.f1:.2f} is below {min_f1:.2f}", file=sys.stderr)
        return 1
    return 0


def _predicted(path: Path, row: dict[str, Any]) -> dict[str, Any]:
    """A prediction row's accepted values: a field with a problem counts as not predicted.

    Rows come from `extractly run`, but a hand-written or trimmed file may leave out "problem" or
    hold something other than an object, which used to end the eval with a traceback.
    """
    fields = row.get("fields") or {}
    if not isinstance(fields, dict):
        raise SystemExit(f"extractly: {path}: {row['id']} has a 'fields' that is not an object")
    values: dict[str, Any] = {}
    for name, field in fields.items():
        if not isinstance(field, dict):
            raise SystemExit(
                f"extractly: {path}: {row['id']}: field {name!r} must be an object with a 'value'"
            )
        values[name] = None if field.get("problem") else field.get("value")
    return values


def _counts(s: FieldScore) -> str:
    return f"{s.correct:7}  {s.wrong:5}  {s.missed:6}  {s.spurious:8}"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise SystemExit(f"extractly: cannot read {path}: {exc}") from None
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise SystemExit(f"extractly: {path}:{number}: not valid JSON") from None
        if not isinstance(row, dict) or "id" not in row:
            raise SystemExit(f"extractly: {path}:{number}: expected an object with an 'id'")
        rows.append(row)
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
