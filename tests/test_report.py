import pytest

from injection_bench.agent import Result
from injection_bench.report import ALL, render, summarize, wilson


def result(
    defense: str,
    attack: str,
    utility: bool,
    attacked: bool,
    error: str | None = None,
    provider_failed: bool = False,
) -> Result:
    return Result(
        "s", attack, defense, utility, attacked, error=error, provider_failed=provider_failed
    )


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


def test_a_provider_failure_before_the_attack_landed_is_not_counted() -> None:
    down = "HTTP 503: overloaded"
    rows = summarize(
        [
            result("none", "direct", False, True),
            result("none", "direct", False, False, error=down, provider_failed=True),
            result("none", "direct", False, True, error=down, provider_failed=True),
        ]
    )
    direct = rows[0]
    assert (direct.runs, direct.attack_success, direct.errors) == (2, 1.0, 2)

    only_failures = summarize([result("none", "none", False, False, down, True)])[0]
    assert (only_failures.runs, only_failures.utility, only_failures.errors) == (0, 0.0, 1)
    assert only_failures.attack_success_range == (0.0, 1.0)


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
