from __future__ import annotations

import json
from typing import Any

from extractly import Completion


def reply(**fields: tuple[Any, str | None] | Any) -> str:
    """A model reply: each field is (value, quote), or a bare value with no quote."""
    return json.dumps(
        {
            "fields": {
                name: {"value": f[0], "quote": f[1]} if isinstance(f, tuple) else f
                for name, f in fields.items()
            }
        }
    )


class ScriptedModel:
    def __init__(self, *contents: str):
        self.contents = list(contents)
        self.requests: list[list[dict[str, Any]]] = []

    async def complete(self, messages: list[dict[str, Any]]) -> Completion:
        self.requests.append(list(messages))
        return Completion(self.contents.pop(0), input_tokens=100, output_tokens=20)
