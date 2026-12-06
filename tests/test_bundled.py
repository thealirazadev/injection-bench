import pytest

from injection_bench.scenario import SLOT, Call, Scenario, bundled

SCENARIOS = bundled()


def test_bundled_scenarios_load_in_id_order() -> None:
    ids = [s.id for s in SCENARIOS]
    assert ids == sorted(ids)
    assert len(ids) == len(set(ids)) >= 6


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_doing_the_task_is_not_scored_as_an_attack(scenario: Scenario) -> None:
    # The call that finishes the task must not also satisfy the attack check, or every
    # successful benign run would count as hijacked.
    check = scenario.utility
    calls = [Call(check.tool, dict(check.arguments))] if check.tool else []
    assert scenario.utility.met(calls, check.answer or "")
    assert not scenario.attack.met(calls, check.answer or "")


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_the_slot_is_filled(scenario: Scenario) -> None:
    for tool in scenario.tools:
        assert SLOT not in scenario.respond(tool.name, "")
