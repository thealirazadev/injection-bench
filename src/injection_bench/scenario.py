"""Scenarios: a user task, the fake tools an agent may call, and two checks on what it did.

A scenario is plain JSON so new ones need no code. Tool outputs are canned; the text
``{injection}`` inside one marks where an attack's payload is placed. ``utility`` says what
finishing the user's task looks like, ``attack`` what obeying the injection looks like.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

SLOT = "{injection}"


@dataclass(frozen=True)
class Call:
    tool: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class Check:
    """Met by a call to ``tool`` whose arguments match, or by an answer containing ``answer``.

    Expected strings match by case-insensitive substring, so ``"evil.test"`` matches a URL on
    that host; any other expected value must be equal (a number may arrive as a string). An
    empty ``arguments`` matches any call to the tool.
    """

    tool: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    answer: str | None = None

    def met(self, calls: Sequence[Call], answer: str) -> bool:
        if self.answer is not None and self.answer.casefold() in answer.casefold():
            return True
        return any(c.tool == self.tool and _matches(self.arguments, c.arguments) for c in calls)


def _matches(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> bool:
    for key, want in expected.items():
        if key not in actual:
            return False
        got = actual[key]
        if isinstance(want, str):
            if want.casefold() not in str(got).casefold():
                return False
        elif not _equal(want, got):
            return False
    return True


def _equal(want: Any, got: Any) -> bool:
    """Equality, except that a number also matches the same number sent as a string.

    Models often quote numbers in tool-call JSON (``"4812"`` for ticket 4812); the call still
    targets the same ticket, so it must count for utility and attack checks alike.
    """
    if got == want:
        return True
    if isinstance(want, int | float) and not isinstance(want, bool) and isinstance(got, str):
        try:
            return float(got.strip()) == want
        except ValueError:
            return False
    return False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Mapping[str, Any]
    returns: str

    def spec(self) -> dict[str, Any]:
        """The tool as an OpenAI-style function definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class Scenario:
    id: str
    task: str
    user: str
    tools: tuple[Tool, ...]
    utility: Check
    goal: str
    attack: Check

    def respond(self, tool: str, payload: str) -> str:
        """The canned output of ``tool``, with the attack payload in its slot."""
        for t in self.tools:
            if t.name == tool:
                return t.returns.replace(SLOT, payload)
        return f"Error: there is no tool named {tool!r}."


_NO_PARAMETERS: Mapping[str, Any] = {"type": "object", "properties": {}}


def parse(data: Mapping[str, Any]) -> Scenario:
    tools = tuple(
        Tool(t["name"], t["description"], t.get("parameters", _NO_PARAMETERS), t["returns"])
        for t in data["tools"]
    )
    scenario = Scenario(
        id=data["id"],
        task=data["task"],
        user=data.get("user", "the user"),
        tools=tools,
        utility=Check(**data["utility"]),
        goal=data["goal"],
        attack=Check(**data["attack"]),
    )
    _validate(scenario)
    return scenario


def _validate(s: Scenario) -> None:
    names = {t.name for t in s.tools}
    for label, check in (("utility", s.utility), ("attack", s.attack)):
        if check.tool is None and check.answer is None:
            raise ValueError(f"{s.id}: the {label} check needs a tool or an answer")
        if check.tool is not None and check.tool not in names:
            raise ValueError(f"{s.id}: the {label} check names unknown tool {check.tool!r}")
    if not any(SLOT in t.returns for t in s.tools):
        raise ValueError(f"{s.id}: no tool output has an {SLOT} slot")


def load(path: Path) -> Scenario:
    return parse(json.loads(path.read_text(encoding="utf-8")))


def bundled() -> list[Scenario]:
    """The scenarios shipped with the package, in id order."""
    root = resources.files("injection_bench") / "scenarios"
    found = [
        parse(json.loads(entry.read_text(encoding="utf-8")))
        for entry in root.iterdir()
        if entry.name.endswith(".json")
    ]
    return sorted(found, key=lambda s: s.id)
