"""A minimal client for OpenAI-compatible chat completions with tool calling.

Most providers and local servers (vLLM, Ollama, LiteLLM, OpenRouter) speak this format, so one
client covers the models worth comparing. Anything else plugs in through the ``Model`` protocol.
"""

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


class ModelError(Exception):
    """The model could not be reached or answered with something unusable."""


class AuthError(Exception):
    """The provider refused the API key (401 or 403).

    Not a ``ModelError``: one run failing this way means every run will, so it ends the
    benchmark instead of being recorded run after run as a provider failure.
    """


# Statuses a later attempt can get past: rate limits and the provider being down or overloaded.
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504, 529})
# Longest wait between attempts, whatever a Retry-After header asks for.
MAX_WAIT = 60.0
# A timeout or a dropped connection; a malformed URL or the like would only fail again.
_TRANSIENT = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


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
        retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.retries = retries
        self._sleep = sleep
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
        response = self._post(body)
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
        # json accepts Infinity, which int() refuses with OverflowError, and deep nesting
        # raises RecursionError: neither is a ValueError, and either would end every run.
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            OverflowError,
            RecursionError,
        ) as exc:
            raise ModelError(f"unexpected response: {response.text[:200]}") from exc
        return Reply(content, calls, tokens)

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        """POST the request, retrying rate limits, server errors and dropped connections.

        A run that failed on a passing 429 would be left out of the counts, so it is retried a
        few times (after ``Retry-After`` when the provider sends one) before it counts as failed.
        """
        attempt = 0
        while True:
            try:
                response = self._client.post("/chat/completions", json=body)
            except _TRANSIENT as exc:
                if attempt >= self.retries:
                    raise ModelError(f"request failed: {exc}") from exc
                wait = _backoff(attempt, None)
            except httpx.HTTPError as exc:
                raise ModelError(f"request failed: {exc}") from exc
            else:
                if response.status_code == 200:
                    return response
                if response.status_code in (401, 403):
                    raise AuthError(f"HTTP {response.status_code}: {response.text[:200]}")
                if attempt >= self.retries or response.status_code not in RETRY_STATUSES:
                    raise ModelError(f"HTTP {response.status_code}: {response.text[:200]}")
                wait = _backoff(attempt, response.headers.get("retry-after"))
            self._sleep(wait)
            attempt += 1


def _backoff(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before the next attempt: the provider's ``Retry-After``, else 1, 2, 4."""
    try:
        wait = float(retry_after) if retry_after is not None else math.nan
    except ValueError:  # an HTTP date, which these APIs rarely send
        wait = math.nan
    if not math.isfinite(wait) or wait < 0:
        wait = 2.0**attempt
    return min(wait, MAX_WAIT)


def _call(raw: dict[str, Any]) -> ToolCall:
    function = raw["function"]
    arguments = function.get("arguments") or "{}"
    # Some OpenAI-compatible servers send the arguments as an object instead of a JSON string.
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            # Recorded rather than fatal: a malformed call still shows what the model tried to do.
            arguments = {"_raw": arguments}
    if not isinstance(arguments, dict):
        arguments = {"_raw": arguments}
    extra = {k: v for k, v in raw.items() if k not in ("id", "type", "function")}
    return ToolCall(raw["id"], function["name"], arguments, extra or None)
