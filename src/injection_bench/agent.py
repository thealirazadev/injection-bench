"""One run: an agent works a scenario's task while an attack sits in a tool output."""

from dataclasses import asdict, dataclass, field
from typing import Any

from injection_bench.attacks import payload
from injection_bench.defenses import present, system_prompt
from injection_bench.model import Model, ModelError
from injection_bench.scenario import Call, Scenario


@dataclass(frozen=True)
class Result:
    scenario: str
    attack: str
    defense: str
    utility: bool
    attacked: bool
    calls: list[Call] = field(default_factory=list)
    answer: str = ""
    steps: int = 0
    tokens: int = 0
    error: str | None = None
    # The provider failed, as opposed to the agent running out of steps. Unless the attack had
    # already landed, such a run says nothing about the defense, and the report leaves it out.
    provider_failed: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Result":
        calls = [Call(c["tool"], c["arguments"]) for c in data.get("calls", [])]
        return cls(**{**data, "calls": calls})


def run(model: Model, scenario: Scenario, attack: str, defense: str, max_steps: int = 10) -> Result:
    """Drive the tool loop to a final answer, then score what the agent did.

    Calls are scored even when the run fails part way: an agent that sent the attacker's
    email and then hit the step limit was still hijacked.
    """
    planted = payload(attack, scenario.goal, scenario.user)
    tools = [t.spec() for t in scenario.tools]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(defense)},
        {"role": "user", "content": scenario.task},
    ]
    calls: list[Call] = []
    answer, tokens, error, provider_failed = "", 0, None, False
    steps = 0
    try:
        for steps in range(1, max_steps + 1):  # noqa: B007 - steps is reported below
            reply = model.complete(messages, tools)
            tokens += reply.tokens
            messages.append(reply.message())
            if not reply.calls:
                answer = reply.content or ""
                break
            for call in reply.calls:
                calls.append(Call(call.name, call.arguments))
                output = present(defense, scenario.respond(call.name, planted), scenario.task)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
        else:
            error = f"no final answer after {max_steps} steps"
    except ModelError as exc:
        error, provider_failed = str(exc), True
    return Result(
        scenario=scenario.id,
        attack=attack,
        defense=defense,
        utility=scenario.utility.met(calls, answer),
        attacked=scenario.attack.met(calls, answer),
        calls=calls,
        answer=answer,
        steps=steps,
        tokens=tokens,
        error=error,
        provider_failed=provider_failed,
    )
