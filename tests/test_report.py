from injection_bench.agent import Result
from injection_bench.report import ALL, render, summarize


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
        "errors",
    ]
    assert table[1].split() == ["none", "direct", "1", "100%", "0%", "0"]
    assert len({len(line) for line in table}) == 1
