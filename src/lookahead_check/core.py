"""Truncation test for look-ahead bias.

Part of lookahead-check by Viprasol Tech Private Limited (https://viprasol.com).

A feature computed at row ``i`` may only use rows ``0..i``. So if we delete every
row from ``k`` onwards and recompute, the values for rows before ``k`` must not
change. Any row that does change was reading the future.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

MIN_ROWS = 4
DEFAULT_CUTS = 8
DEFAULT_RTOL = 1e-9
DEFAULT_ATOL = 1e-12


class LookaheadCheckError(ValueError):
    """The check could not be run (bad arguments or a misaligned output)."""


class LookaheadError(AssertionError):
    """Raised by :func:`assert_no_lookahead` when a function reads future rows."""


@dataclass(frozen=True)
class Leak:
    """Rows of one output column that changed when rows from ``cut`` on were removed."""

    column: str
    cut: int
    first_index: int
    last_index: int
    mismatches: int

    @property
    def lookahead(self) -> int:
        """Proven reach into the future: row ``first_index`` used a row at or after ``cut``."""
        return self.cut - self.first_index


@dataclass(frozen=True)
class Report:
    name: str
    rows: int
    cuts: tuple[int, ...]
    leaks: tuple[Leak, ...]

    @property
    def ok(self) -> bool:
        return not self.leaks

    @property
    def lookahead(self) -> int:
        """The function reads at least this many rows ahead (0 when clean)."""
        return max((leak.lookahead for leak in self.leaks), default=0)

    @property
    def columns(self) -> tuple[str, ...]:
        """Names of the output columns that leak."""
        return tuple(sorted({leak.column for leak in self.leaks}))

    def worst(self, column: str | None = None) -> Leak | None:
        """The leak with the longest reach, optionally for one column."""
        leaks = [leak for leak in self.leaks if column is None or leak.column == column]
        return max(leaks, key=lambda leak: leak.lookahead, default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "rows": self.rows,
            "cuts": list(self.cuts),
            "lookahead": self.lookahead,
            "leaks": [{**asdict(leak), "lookahead": leak.lookahead} for leak in self.leaks],
        }


def _prefix(data: Any, k: int) -> Any:
    """First ``k`` rows as a fresh object, so the function cannot mutate the caller's data."""
    return copy.deepcopy(data.iloc[:k] if hasattr(data, "iloc") else data[:k])


def _to_list(values: Any) -> list[Any]:
    return list(values.tolist()) if hasattr(values, "tolist") else list(values)


def _columns(output: Any) -> dict[str, list[Any]]:
    """Normalise a Series, DataFrame, ndarray, mapping or plain sequence to named columns."""
    if hasattr(output, "columns") and hasattr(output, "iloc"):
        return {str(name): _to_list(output[name]) for name in output.columns}
    if isinstance(output, Mapping):
        return {str(name): _to_list(values) for name, values in output.items()}
    values = _to_list(output)
    if values and isinstance(values[0], list):
        return {str(j): [row[j] for row in values] for j in range(len(values[0]))}
    return {"value": values}


def _missing(x: Any) -> bool:
    if x is None:
        return True
    try:
        return bool(x != x)  # NaN and NaT
    except TypeError:  # pandas.NA refuses to be a bool
        return True


def _same(a: Any, b: Any, rtol: float, atol: float) -> bool:
    if _missing(a) or _missing(b):
        return _missing(a) and _missing(b)
    if isinstance(a, int | float) and isinstance(b, int | float):
        return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
    return bool(a == b)


def _run(func: Callable[[Any], Any], data: Any, k: int, name: str) -> dict[str, list[Any]]:
    columns = _columns(func(_prefix(data, k)))
    for column, values in columns.items():
        if len(values) != k:
            raise LookaheadCheckError(
                f"{name}: column {column!r} has {len(values)} rows for {k} input rows. "
                "The output must line up one-to-one with the input, so keep the warm-up "
                "NaNs instead of dropping them."
            )
    return columns


def _pick_cuts(n: int, n_cuts: int) -> tuple[int, ...]:
    if n_cuts < 1:
        raise LookaheadCheckError("n_cuts must be at least 1")
    low, high = n // 2, n - 1  # n - 1 always runs: it is what catches a one-row peek
    if n_cuts == 1:
        return (high,)
    return tuple(sorted({low + (high - low) * j // (n_cuts - 1) for j in range(n_cuts)}))


def check(
    func: Callable[[Any], Any],
    data: Any,
    *,
    cuts: Sequence[int] | None = None,
    n_cuts: int = DEFAULT_CUTS,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    name: str | None = None,
) -> Report:
    """Check whether ``func(data)`` reads future rows.

    ``data`` is anything sliceable by row (a list, NumPy array, pandas Series or
    DataFrame). ``func`` must return one value per input row: a sequence, array,
    Series, DataFrame or mapping of column name to sequence.

    ``func`` is called once on all rows and once per cut on the first ``cut`` rows.
    By default ``n_cuts`` cuts are spread over the second half of the data.
    """
    label = name or str(getattr(func, "__name__", "function"))
    n = len(data)
    if n < MIN_ROWS:
        raise LookaheadCheckError(f"need at least {MIN_ROWS} rows, got {n}")
    chosen = tuple(sorted(set(cuts))) if cuts is not None else _pick_cuts(n, n_cuts)
    if not chosen or chosen[0] < 1 or chosen[-1] > n - 1:
        raise LookaheadCheckError(f"cuts must be between 1 and {n - 1}, got {list(chosen)}")

    full = _run(func, data, n, label)
    leaks: list[Leak] = []
    for k in chosen:
        part = _run(func, data, k, label)
        if part.keys() != full.keys():
            raise LookaheadCheckError(
                f"{label}: output columns changed between runs "
                f"({sorted(full)} on all rows, {sorted(part)} on the first {k})"
            )
        for column, values in part.items():
            reference = full[column]
            bad = [i for i in range(k) if not _same(values[i], reference[i], rtol, atol)]
            if bad:
                leaks.append(Leak(column, k, bad[0], bad[-1], len(bad)))
    return Report(label, n, chosen, tuple(leaks))


def assert_no_lookahead(func: Callable[[Any], Any], data: Any, **options: Any) -> None:
    """Raise :class:`LookaheadError` if ``func`` reads future rows. Handy in pytest."""
    report = check(func, data, **options)
    if report.ok:
        return
    lines = [describe(report, column) for column in report.columns]
    raise LookaheadError(f"{report.name} reads future data:\n  " + "\n  ".join(lines))


def describe(report: Report, column: str) -> str:
    """One line on the worst leak of ``column``."""
    leak = report.worst(column)
    if leak is None:
        return f"{column}: clean"
    rows = "row" if leak.lookahead == 1 else "rows"
    return (
        f"{column}: reads at least {leak.lookahead} {rows} ahead "
        f"({leak.mismatches} of the first {leak.cut} rows changed once later rows were removed, "
        f"from row {leak.first_index})"
    )
