"""Command line: ``lookahead-check features.py:sma --data prices.csv``.

Part of lookahead-check by Viprasol Tech Private Limited (https://viprasol.com).
"""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from lookahead_check import __version__
from lookahead_check.core import (
    DEFAULT_ATOL,
    DEFAULT_CUTS,
    DEFAULT_RTOL,
    LookaheadCheckError,
    Report,
    check,
    describe,
)

EXIT_LEAK = 1
EXIT_ERROR = 2


def load_target(target: str) -> Callable[[Any], Any]:
    """Resolve ``path/to/file.py:func`` or ``package.module:func`` to a callable."""
    source, sep, attr = target.rpartition(":")
    if not sep or not source or not attr:
        raise LookaheadCheckError(f"{target!r}: expected FILE.py:FUNCTION or MODULE:FUNCTION")
    if source.endswith(".py"):
        path = Path(source)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None or not path.is_file():
            raise LookaheadCheckError(f"{source}: file not found")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        sys.path.insert(0, str(path.parent.resolve()))  # let the file import its neighbours
        spec.loader.exec_module(module)
    else:
        if "" not in sys.path:
            sys.path.insert(0, "")
        try:
            module = importlib.import_module(source)
        except ImportError as exc:
            raise LookaheadCheckError(f"{source}: cannot import ({exc})") from exc
    func = getattr(module, attr, None)
    if not callable(func):
        raise LookaheadCheckError(f"{target!r}: no function named {attr!r}")
    return func  # type: ignore[no-any-return]


def _number(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        return text


def load_data(path: str, loader: str, index_col: str | None) -> Any:
    """Read the CSV as a pandas DataFrame, or as a list of dict rows without pandas."""
    if not Path(path).is_file():
        raise LookaheadCheckError(f"{path}: file not found")
    if loader != "rows":
        try:
            pandas: Any = importlib.import_module("pandas")
        except ImportError as exc:
            if loader == "pandas":
                raise LookaheadCheckError("pandas is not installed") from exc
        else:
            return pandas.read_csv(path, index_col=index_col, parse_dates=index_col is not None)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def render(reports: Sequence[Report]) -> str:
    lines = []
    for report in reports:
        lines.append(f"{'PASS' if report.ok else 'FAIL'}  {report.name}")
        lines.extend(f"      {describe(report, column)}" for column in report.columns)
    failed = sum(not report.ok for report in reports)
    rows, cuts = reports[0].rows, len(reports[0].cuts)
    lines.append("")
    lines.append(
        f"{failed} of {len(reports)} function(s) read future data ({rows} rows, {cuts} cuts each)"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lookahead-check",
        description="Find look-ahead bias in indicator and feature functions by recomputing "
        "them on truncated data. Exits 1 when any function reads future rows.",
    )
    parser.add_argument("targets", nargs="+", metavar="TARGET", help="FILE.py:FUNC or MODULE:FUNC")
    parser.add_argument("--data", required=True, help="CSV file passed to each function")
    parser.add_argument("--index-col", help="CSV column to use as the DataFrame index (pandas)")
    parser.add_argument(
        "--loader",
        choices=["auto", "pandas", "rows"],
        default="auto",
        help="pass a pandas DataFrame or a list of dict rows (auto: pandas if installed)",
    )
    parser.add_argument(
        "--cuts", type=int, default=DEFAULT_CUTS, help="number of truncation points"
    )
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL, help="relative tolerance")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL, help="absolute tolerance")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        data = load_data(args.data, args.loader, args.index_col)
        reports = [
            check(
                load_target(target),
                data,
                n_cuts=args.cuts,
                rtol=args.rtol,
                atol=args.atol,
                name=target,
            )
            for target in args.targets
        ]
    except LookaheadCheckError as exc:
        print(f"lookahead-check: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # a crash in the data or the user's function is not a leak
        print(f"lookahead-check: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if args.json:
        print(json.dumps([report.to_dict() for report in reports], indent=2))
    else:
        print(render(reports))
    return EXIT_LEAK if any(not report.ok for report in reports) else 0
