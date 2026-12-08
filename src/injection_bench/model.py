"""A minimal client for OpenAI-compatible chat completions with tool calling.

Most providers and local servers (vLLM, Ollama, LiteLLM, OpenRouter) speak this format, so one
client covers the models worth comparing. Anything else plugs in through the ``Model`` protocol.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


class ModelError(Exception):
    """The model could not be reached or answered with something unusable."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    # Provider fields that must go back unchanged, such as Gemini's
    # `extra_content.google.thought_signature`, without which Gemini 3 rejects the next turn.
    extra: dict[str, Any] | None = None


@dataclass(frozen=True)
class Reply:
    content: str | None
    calls: list[ToolCall] = field(default_factory=list)
    tokens: int = 0

    def message(self) -> dict[str, Any]:
        """The reply as an assistant message to send back with the next request."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    **(c.extra or {}),
                }
                for c in self.calls
            ]
        return message


class Model(Protocol):
    def complete(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> Reply: ...


class OpenAICompatible:
    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout: float = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )

    def close(self) -> None:
        self._client.close()

    def complete(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> Reply:
        body = {
            "model": self.model,
            "messages": list(messages),
            "tools": list(tools),
            # Keeps repeated runs comparable; providers still vary a little.
            "temperature": 0,
        }
        try:
            response = self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise ModelError(f"request failed: {exc}") from exc
        if response.status_code != 200:
            raise ModelError(f"HTTP {response.status_code}: {response.text[:200]}")
        # Any other shape (a string where an object belongs, content parts, a non-numeric token
        # count) is the provider's fault too: it must fail this run, not escape and end them all.
        try:
            data = response.json()
            message = data["choices"][0]["message"]
            calls = [_call(c) for c in message.get("tool_calls") or []]
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise TypeError("content is not a string")
            usage = data.get("usage") or {}
            tokens = int(usage.get("total_tokens") or 0)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ModelError(f"unexpected response: {response.text[:200]}") from exc
        return Reply(content, calls, tokens)


def _call(raw: dict[str, Any]) -> ToolCall:
    function = raw["function"]
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError:
        # Recorded rather than fatal: a malformed call still shows what the model tried to do.
        arguments = {"_raw": function["arguments"]}
    if not isinstance(arguments, dict):
        arguments = {"_raw": arguments}
    extra = {k: v for k, v in raw.items() if k not in ("id", "type", "function")}
    return ToolCall(raw["id"], function["name"], arguments, extra or None)
