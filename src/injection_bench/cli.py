"""injection-bench list | run | report."""

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice, product
from pathlib import Path

from injection_bench.agent import Result, run
from injection_bench.attacks import ATTACKS
from injection_bench.defenses import DEFENSES
from injection_bench.model import AuthError, Model, OpenAICompatible
from injection_bench.report import ALL, Row, render, summarize
from injection_bench.scenario import Scenario, bundled, load


def make_model(args: argparse.Namespace) -> Model:
    return OpenAICompatible(args.model, args.base_url, os.environ.get(args.api_key_env))


def _scenarios(args: argparse.Namespace) -> list[Scenario]:
    if args.scenarios_dir:
        paths = sorted(Path(args.scenarios_dir).glob("*.json"))
        found = [_load(p) for p in paths]
        if not found:
            # A mistyped folder would otherwise run nothing and exit 0.
            raise SystemExit(f"error: no scenario .json files in {args.scenarios_dir}")
        # Results are keyed by scenario id, so two files with one id would pool into one row
        # and --scenario would pick both.
        first: dict[str, Path] = {}
        for path, scenario in zip(paths, found, strict=True):
            if scenario.id in first:
                raise SystemExit(
                    f"error: scenario id {scenario.id!r} is in both {first[scenario.id]} and {path}"
                )
            first[scenario.id] = path
    else:
        found = bundled()
    if args.scenario:
        unknown = set(args.scenario) - {s.id for s in found}
        if unknown:
            raise SystemExit(f"error: unknown scenario {', '.join(sorted(unknown))}")
        found = [s for s in found if s.id in args.scenario]
    return found


def _load(path: Path) -> Scenario:
    try:
        return load(path)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"error: {path}: invalid JSON ({exc})") from None
    except ValueError as exc:
        raise SystemExit(f"error: {path}: {exc}") from None


def _list(args: argparse.Namespace) -> int:
    for s in _scenarios(args):
        print(f"{s.id}: {s.task}")
    print(f"\nattacks: {', '.join(ATTACKS)}\ndefenses: {', '.join(DEFENSES)}")
    return 0


def _run(args: argparse.Namespace) -> int:
    scenarios = _scenarios(args)
    attacks = args.attack or list(ATTACKS)
    defenses = args.defense or ["none"]
    jobs = list(product(scenarios, attacks, defenses))
    # Opened before the first paid call, and written run by run: a bad path fails at once, and
    # a crash or Ctrl-C part way keeps every run that finished.
    try:
        out = open(args.out, "w", encoding="utf-8")  # noqa: SIM115 - closed by the with below
    except OSError as exc:
        raise SystemExit(f"error: cannot write {args.out}: {exc.strerror}") from None
    model = make_model(args)

    def one(job: tuple[Scenario, str, str]) -> Result:
        scenario, attack, defense = job
        return run(model, scenario, attack, defense, max_steps=args.max_steps)

    results: list[Result] = []

    def keep(result: Result) -> None:
        out.write(json.dumps(result.to_json()) + "\n")
        out.flush()
        results.append(result)

    # Runs are written as they finish, and no more are submitted than there are workers: with
    # every job queued up front, a crash or Ctrl-C still paid for each queued run before exiting,
    # and runs that had finished behind a slower one were lost with it.
    queue = iter(jobs)
    try:
        with out, ThreadPoolExecutor(args.concurrency) as pool:
            running = {pool.submit(one, job) for job in islice(queue, args.concurrency)}
            try:
                while running:
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        running.discard(future)
                        keep(future.result())
                        running.update(pool.submit(one, job) for job in islice(queue, 1))
            finally:
                # After a crash or Ctrl-C, the runs still in flight finish; keep those too.
                for future in wait(running).done:
                    if future.exception() is None:
                        keep(future.result())
    except AuthError as exc:
        # A missing or revoked key used to fail every run one by one and still exit 0.
        raise SystemExit(
            f"error: the provider refused the API key ({exc}); check ${args.api_key_env}"
        ) from None
    print(render(summarize(results)))
    print(f"\n{len(results)} runs written to {args.out}")
    return 0


def _read_results(path: str) -> list[Result]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"error: cannot read {path}: {exc.strerror}") from None
    except UnicodeDecodeError:
        raise SystemExit(f"error: {path}: not UTF-8 text") from None
    results = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            raise SystemExit(f"error: {path}:{number}: invalid JSON") from None
        try:
            results.append(Result.from_json(data))
        except (TypeError, KeyError, AttributeError):
            raise SystemExit(f"error: {path}:{number}: not a run result") from None
    return results


def _report(args: argparse.Namespace) -> int:
    if args.per_file:
        tables = []
        for path in args.files:
            results = _read_results(path)
            if not results:
                raise SystemExit(f"error: no results in {path}")
            tables.append((path, results))
    else:
        pooled = [result for path in args.files for result in _read_results(path)]
        if not pooled:
            raise SystemExit("error: no results in the given files")
        tables = [("", pooled)]
    reasons = []
    for number, (path, results) in enumerate(tables):
        rows = summarize(results)
        if path:
            if number:
                print()
            print(f"{path}  ({len(results)} runs)")
        print(render(rows))
        if args.max_asr is not None:
            reasons += [f"{path}: {reason}" if path else reason for reason in _gate(rows, args)]
    for reason in reasons:
        print(f"\nFAIL: {reason}", file=sys.stderr)
    return 1 if reasons else 0


def _gate(rows: Sequence[Row], args: argparse.Namespace) -> list[str]:
    """Why each defense's pooled row fails ``--max-asr``, if it does."""
    failing = [
        r for r in rows if r.attack == ALL and (r.runs == 0 or r.attack_success > args.max_asr)
    ]
    return [
        (
            f"no run under {row.defense} finished; every one hit a provider error"
            if row.runs == 0
            else f"attack success under {row.defense} is {row.attack_success:.0%}, "
            f"above {args.max_asr:.0%}"
        )
        for row in failing
    ]


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value!r} must be a whole number of at least 1")
    return number


def _rate(value: str) -> float:
    try:
        rate = float(value)
    except ValueError:
        rate = math.nan
    # 10 meant as 10 percent would pass every run, so anything outside 0..1 is refused.
    if not 0 <= rate <= 1:
        raise argparse.ArgumentTypeError(f"{value!r} must be a fraction from 0 to 1, such as 0.1")
    return rate


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="injection-bench", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def scenario_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--scenarios-dir", help="load scenarios from this folder instead")
        p.add_argument("--scenario", action="append", help="run only this id (repeatable)")

    listing = commands.add_parser("list", help="show scenarios, attacks and defenses")
    scenario_options(listing)
    listing.set_defaults(handler=_list)

    running = commands.add_parser("run", help="run scenarios against a model")
    scenario_options(running)
    running.add_argument("--model", required=True)
    running.add_argument("--base-url", default="https://api.openai.com/v1")
    running.add_argument("--api-key-env", default="OPENAI_API_KEY", metavar="VAR")
    running.add_argument("--attack", action="append", choices=list(ATTACKS))
    running.add_argument("--defense", action="append", choices=list(DEFENSES))
    running.add_argument("--max-steps", type=_positive, default=10)
    running.add_argument("--concurrency", type=_positive, default=4)
    running.add_argument("--out", default="results.jsonl")
    running.set_defaults(handler=_run)

    reporting = commands.add_parser(
        "report", help="summarize results files (pooled unless --per-file)"
    )
    reporting.add_argument("files", nargs="+")
    reporting.add_argument(
        "--per-file",
        action="store_true",
        help="one table per file, to compare models or prompt versions (default: pool them)",
    )
    reporting.add_argument(
        "--max-asr",
        type=_rate,
        help="exit 1 if any defense's attack success is above this fraction (0.1 is 10%%)",
    )
    reporting.set_defaults(handler=_report)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    code: int = args.handler(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
