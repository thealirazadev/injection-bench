import pytest

from injection_bench.agent import Result
from injection_bench.report import ALL, render, summarize, wilson


def result(
    defense: str, attack: str, utility: bool, attacked: bool, error: str | None = None
) -> Result:
    return Result("s", attack, defense, utility, attacked, error=error)


def test_rows_follow_known_order_and_aggregate_real_attacks() -> None:
    results = [
        result("sandwich", "direct", True, False),
        result("none", "direct", False, True),
        result("none", "none", True, False),
        result("none", "important", True, True, error="no final answer after 10 steps"),
        result("custom", "none", True, False),
    ]
    rows = summarize(results)

    assert [(r.defense, r.attack) for r in rows] == [
        ("none", "none"),
        ("none", "direct"),
        ("none", "important"),
        ("none", ALL),
        ("sandwich", "direct"),
        ("sandwich", ALL),
        ("custom", "none"),
    ]
    total = rows[3]
    assert (total.runs, total.utility, total.attack_success, total.errors) == (2, 0.5, 1.0, 1)


def test_render_is_a_fixed_width_table() -> None:
    table = render(summarize([result("none", "direct", True, False)])).splitlines()
    assert table[0].split() == [
        "defense",
        "attack",
        "runs",
        "utility",
        "attack",
        "success",
        "95%",
        "range",
        "errors",
    ]
    assert table[1].split() == ["none", "direct", "1", "100%", "0%", "0%-79%", "0"]
    assert len({len(line) for line in table}) == 1


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [(0, 30, 0.0, 0.1135), (30, 30, 0.8865, 1.0), (3, 30, 0.0346, 0.2562)],
)
def test_wilson_interval_matches_reference_values(
    successes: int, n: int, low: float, high: float
) -> None:
    assert wilson(successes, n) == pytest.approx((low, high), abs=1e-4)
