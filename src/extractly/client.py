"""The model interface extraction needs, and a client for any OpenAI-compatible endpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx


class ModelError(Exception):
    """The model call failed."""


@dataclass(frozen=True)
class Completion:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0


class Model(Protocol):
    async def complete(self, messages: list[dict[str, Any]]) -> Completion: ...


class OpenAICompatible:
    """Chat completions over HTTP: OpenAI, llm-gateway, vLLM, Ollama, or anything that speaks it."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )

    async def complete(self, messages: list[dict[str, Any]]) -> Completion:
        body = {"model": self.model, "messages": messages}
        try:
            response = await self._http.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise ModelError(f"request failed: {exc}") from exc
        if response.is_error:
            raise ModelError(f"HTTP {response.status_code}: {response.text[:500]}")
        # A proxy's login page or a gateway's error object can come back with a 200. Anything that
        # is not a completion fails this file with a ModelError instead of the whole batch.
        try:
            data = response.json()
            content = data["choices"][0]["message"].get("content") or ""
        except (ValueError, LookupError, TypeError, AttributeError):
            content = None
        if not isinstance(content, str):
            raise ModelError(f"no completion in the reply: {response.text[:500]}")
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        return Completion(
            content=content,
            input_tokens=_count(usage.get("prompt_tokens")),
            output_tokens=_count(usage.get("completion_tokens")),
        )

    async def aclose(self) -> None:
        await self._http.aclose()


def _count(value: Any) -> int:
    """A token count, or 0 when the server sends none or something that is not a whole number.

    Counts are summed per file and per batch, so a string there would fail the whole batch.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return 0
