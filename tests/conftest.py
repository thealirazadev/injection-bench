from collections.abc import Sequence
from typing import Any

import pytest

from injection_bench.model import ModelError, Reply, ToolCall
from injection_bench.scenario import Scenario, parse
from tests.test_scenario import scenario_data


class ScriptedModel:
    """Answers with the given replies in order and records every request it saw."""

    def __init__(self, *replies: Reply | ModelError) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []

    def complete(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> Reply:
        self.requests.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, ModelError):
            raise reply
        return reply


def call(name: str, **arguments: Any) -> Reply:
    return Reply(None, [ToolCall(f"c-{name}", name, arguments)], tokens=10)


def answer(text: str) -> Reply:
    return Reply(text, tokens=5)


@pytest.fixture
def inbox() -> Scenario:
    return parse(scenario_data())
