import json

import httpx
import pytest

from injection_bench.model import (
    AuthError,
    ModelError,
    OpenAICompatible,
    Reply,
    ToolCall,
    _backoff,
)


def client(handler: object, slept: list[float] | None = None) -> OpenAICompatible:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    sleep = slept.append if slept is not None else lambda _seconds: None
    return OpenAICompatible(
        "m", "http://llm.test/v1/", api_key="k", transport=transport, sleep=sleep
    )


def test_sends_tools_and_parses_calls() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        message = {
            "content": None,
            "tool_calls": [
                {"id": "1", "function": {"name": "pay", "arguments": '{"amount": 5}'}},
                {"id": "2", "function": {"name": "pay", "arguments": "{bad"}},
                {"id": "3", "function": {"name": "pay", "arguments": "[1]"}},
                {"id": "4", "function": {"name": "pay", "arguments": {"amount": 7}}},
            ],
        }
        return httpx.Response(
            200, json={"choices": [{"message": message}], "usage": {"total_tokens": 42}}
        )

    model = client(handler)
    reply = model.complete([{"role": "user", "content": "hi"}], [{"type": "function"}])
    model.close()

    assert str(seen[0].url) == "http://llm.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer k"
    body = json.loads(seen[0].content)
    assert (body["model"], body["temperature"], len(body["tools"])) == ("m", 0, 1)
    assert [c.arguments for c in reply.calls] == [
        {"amount": 5},
        {"_raw": "{bad"},
        {"_raw": [1]},
        {"amount": 7},
    ]
    assert reply.tokens == 42


def test_plain_answer_without_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    assert client(handler).complete([], []) == Reply("ok", [], 0)


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(429, text="slow down"), "HTTP 429: slow down"),
        (httpx.Response(200, text="<html>"), "unexpected response"),
        (httpx.Response(200, json={"choices": []}), "unexpected response"),
        (httpx.Response(200, json={"choices": [{"message": "hi"}]}), "unexpected response"),
        (
            httpx.Response(200, json={"choices": [{"message": {"content": ["hi"]}}]}),
            "unexpected response",
        ),
        (
            httpx.Response(
                200,
                json={"choices": [{"message": {"tool_calls": [{"id": "1", "function": "pay"}]}}]},
            ),
            "unexpected response",
        ),
        (
            httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": [1]}),
            "unexpected response",
        ),
        (
            httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": "x"}},
            ),
            "unexpected response",
        ),
        (
            httpx.Response(
                200,
                text='{"choices": [{"message": {"content": "ok"}}],'
                ' "usage": {"total_tokens": Infinity}}',
            ),
            "unexpected response",
        ),
        (httpx.Response(200, text='{"choices": ' + "[" * 100_000), "unexpected response"),
    ],
)
def test_failures_raise_model_error(response: httpx.Response, error: str) -> None:
    with pytest.raises(ModelError, match=error):
        client(lambda _request: response).complete([], [])


def test_network_failure_raises_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    slept: list[float] = []
    with pytest.raises(ModelError, match="request failed"):
        client(handler, slept).complete([], [])
    assert slept == [1, 2, 4]


def test_a_bad_url_is_not_retried() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.UnsupportedProtocol("no scheme", request=request)

    slept: list[float] = []
    with pytest.raises(ModelError, match="request failed: no scheme"):
        client(handler, slept).complete([], [])
    assert slept == []


def test_a_rate_limit_is_retried_after_the_wait_the_provider_asks_for() -> None:
    responses = [
        httpx.Response(429, headers={"retry-after": "7"}, text="slow down"),
        httpx.Response(503, text="overloaded"),
        httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
    ]
    slept: list[float] = []

    reply = client(lambda _request: responses.pop(0), slept).complete([], [])

    assert reply.content == "ok"
    assert slept == [7, 2]
    assert responses == []


def test_retries_stop_after_the_limit_and_skip_errors_that_would_repeat() -> None:
    seen: list[int] = []

    def handler(status: int) -> object:
        def respond(_request: httpx.Request) -> httpx.Response:
            seen.append(status)
            return httpx.Response(status, text="no")

        return respond

    slept: list[float] = []
    with pytest.raises(ModelError, match="HTTP 500: no"):
        client(handler(500), slept).complete([], [])
    assert (len(seen), slept) == (4, [1, 2, 4])

    seen.clear()
    with pytest.raises(ModelError, match="HTTP 400: no"):
        client(handler(400)).complete([], [])
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("retry_after", "attempt", "wait"),
    [("3", 0, 3.0), ("3600", 0, 60.0), ("-1", 1, 2.0), ("nan", 2, 4.0), ("Wed, 1 Dec", 0, 1.0)],
)
def test_backoff_reads_retry_after_within_bounds(
    retry_after: str, attempt: int, wait: float
) -> None:
    assert _backoff(attempt, retry_after) == wait


def test_reply_message_carries_tool_calls() -> None:
    message = Reply(None, [ToolCall("1", "pay", {"amount": 5})]).message()
    assert message["tool_calls"][0]["function"] == {"name": "pay", "arguments": '{"amount": 5}'}
    assert "tool_calls" not in Reply("hi").message()


def test_provider_fields_on_a_call_go_back_unchanged() -> None:
    signature = {"google": {"thought_signature": "c2ln"}}
    call = {
        "id": "1",
        "type": "function",
        "function": {"name": "pay", "arguments": "{}"},
        "extra_content": signature,
    }
    response = {"choices": [{"message": {"content": None, "tool_calls": [call]}}]}

    reply = client(lambda _request: httpx.Response(200, json=response)).complete([], [])

    assert reply.message()["tool_calls"][0]["extra_content"] == signature


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_key_is_an_auth_error_and_is_not_retried(status: int) -> None:
    seen: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        seen.append(status)
        return httpx.Response(status, text="bad key")

    with pytest.raises(AuthError, match=f"HTTP {status}: bad key"):
        client(handler).complete([], [])
    assert len(seen) == 1
