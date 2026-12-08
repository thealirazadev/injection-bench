import json

import httpx
import pytest

from injection_bench.model import ModelError, OpenAICompatible, Reply, ToolCall


def client(handler: object) -> OpenAICompatible:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    return OpenAICompatible("m", "http://llm.test/v1/", api_key="k", transport=transport)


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
    assert [c.arguments for c in reply.calls] == [{"amount": 5}, {"_raw": "{bad"}, {"_raw": [1]}]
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
    ],
)
def test_failures_raise_model_error(response: httpx.Response, error: str) -> None:
    with pytest.raises(ModelError, match=error):
        client(lambda _request: response).complete([], [])


def test_network_failure_raises_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ModelError, match="request failed"):
        client(handler).complete([], [])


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
