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


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, text="<html>gateway login</html>"),
        httpx.Response(200, json={"error": {"message": "quota exceeded"}}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": [{"type": "text"}]}}]}),
    ],
)
async def test_a_reply_without_a_completion_is_a_model_error(reply: httpx.Response) -> None:
    model = OpenAICompatible("m", transport=httpx.MockTransport(lambda request: reply))
    with pytest.raises(ModelError, match="no completion in the reply"):
        await model.complete([])
    await model.aclose()


async def test_null_usage_counts_are_zero() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": None}}
        return httpx.Response(200, json=body)

    model = OpenAICompatible("m", transport=httpx.MockTransport(handler))
    assert await model.complete([]) == Completion("{}", 0, 0)
    await model.aclose()


@pytest.mark.parametrize(
    ("usage", "tokens"),
    [
        ("n/a", (0, 0)),
        ({"prompt_tokens": "7", "completion_tokens": 2.0}, (0, 2)),
        ({"prompt_tokens": True, "completion_tokens": 2.5}, (0, 0)),
    ],
)
async def test_usage_counts_that_are_not_whole_numbers_are_zero(
    usage: object, tokens: tuple[int, int]
) -> None:
    # A string count summed into the batch total used to fail every file in the batch.
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": {"content": "{}"}}], "usage": usage}
        return httpx.Response(200, json=body)

    model = OpenAICompatible("m", transport=httpx.MockTransport(handler))
    assert await model.complete([]) == Completion("{}", *tokens)
    await model.aclose()
