import json

import httpx
import pytest

from extractly import Completion, ModelError, OpenAICompatible


async def test_posts_messages_and_reads_content_and_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            },
        )

    model = OpenAICompatible(
        "m", "https://gw.test/v1/", "sk", transport=httpx.MockTransport(handler)
    )
    assert await model.complete([{"role": "user", "content": "x"}]) == Completion("{}", 7, 2)
    await model.aclose()
    assert str(seen[0].url) == "https://gw.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk"
    assert json.loads(seen[0].content) == {
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
    }


async def test_failures_become_model_errors() -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    def limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="slow down")

    with pytest.raises(ModelError, match="request failed: refused"):
        await OpenAICompatible("m", transport=httpx.MockTransport(refused)).complete([])
    with pytest.raises(ModelError, match="HTTP 429: slow down"):
        await OpenAICompatible("m", transport=httpx.MockTransport(limited)).complete([])
