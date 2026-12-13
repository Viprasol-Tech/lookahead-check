import math

import pandas as pd
import pytest

from lookahead_check import (
    LookaheadCheckError,
    LookaheadError,
    assert_no_lookahead,
    check,
)

PRICES = [100.0 + math.sin(i / 3.0) * 5 + i * 0.1 for i in range(80)]


def trailing_mean(xs: list[float]) -> list[float]:
    return [sum(xs[max(0, i - 4) : i + 1]) / len(xs[max(0, i - 4) : i + 1]) for i in range(len(xs))]


def centered_mean(xs: list[float]) -> list[float]:
    return [sum(xs[max(0, i - 2) : i + 3]) / len(xs[max(0, i - 2) : i + 3]) for i in range(len(xs))]


def next_value(xs: list[float]) -> list[float]:
    return [*xs[1:], float("nan")]


def full_sample_zscore(xs: list[float]) -> list[float]:
    mean = sum(xs) / len(xs)
    return [x - mean for x in xs]


def test_trailing_window_is_clean() -> None:
    report = check(trailing_mean, PRICES)
    assert report.ok
    assert report.lookahead == 0
    assert report.rows == 80
    assert report.cuts[-1] == 79


def test_shift_minus_one_peeks_one_row() -> None:
    report = check(next_value, PRICES)
    assert not report.ok
    assert report.lookahead == 1


def test_centered_window_reports_half_width() -> None:
    assert check(centered_mean, PRICES).lookahead == 2


def test_full_sample_statistic_leaks_into_every_row() -> None:
    report = check(full_sample_zscore, PRICES, cuts=[40])
    worst = report.worst()
    assert worst is not None
    assert (worst.cut, worst.first_index, worst.mismatches) == (40, 0, 40)
    assert report.lookahead == 40


def test_leading_nan_warmup_is_not_a_leak() -> None:
    def warmup(xs: list[float]) -> list[float]:
        return [float("nan")] * 3 + xs[: len(xs) - 3]

    assert check(warmup, PRICES).ok


def test_float_noise_within_tolerance_is_ignored() -> None:
    def noisy(xs: list[float]) -> list[float]:
        bump = 1e-13 if len(xs) == len(PRICES) else 0.0
        return [x + bump for x in xs]

    assert check(noisy, PRICES).ok
    assert not check(noisy, PRICES, rtol=0.0, atol=0.0).ok


def test_pandas_series_and_dataframe_columns() -> None:
    df = pd.DataFrame({"close": PRICES})

    def features(frame: pd.DataFrame) -> pd.DataFrame:
        close = frame["close"]
        return pd.DataFrame(
            {
                "sma": close.rolling(5).mean(),
                "z": (close - close.mean()) / close.std(),
                "label": close.pct_change().shift(-1),
            }
        )

    assert check(lambda f: f["close"].rolling(5).mean(), df).ok
    report = check(features, df)
    assert report.columns == ("label", "z")
    by_column = {c: max(x.lookahead for x in report.leaks if x.column == c) for c in report.columns}
    assert by_column["label"] == 1
    assert by_column["z"] > 1


def test_function_mutating_its_input_does_not_corrupt_the_check() -> None:
    df = pd.DataFrame({"close": PRICES})

    def mutating(frame: pd.DataFrame) -> pd.Series:
        frame["close"] = frame["close"].shift(-1)
        return frame["close"]

    assert check(mutating, df).lookahead == 1
    assert df["close"].tolist() == PRICES


def test_misaligned_output_is_rejected() -> None:
    with pytest.raises(LookaheadCheckError, match="78 rows for 80"):
        check(lambda xs: xs[2:], PRICES)


def test_bad_arguments_are_rejected() -> None:
    with pytest.raises(LookaheadCheckError, match="at least 4 rows"):
        check(trailing_mean, [1.0, 2.0])
    with pytest.raises(LookaheadCheckError, match="between 1 and 79"):
        check(trailing_mean, PRICES, cuts=[80])
    with pytest.raises(LookaheadCheckError, match="n_cuts"):
        check(trailing_mean, PRICES, n_cuts=0)


def test_assert_helper_and_serialisation() -> None:
    assert_no_lookahead(trailing_mean, PRICES)
    with pytest.raises(LookaheadError, match="at least 1 row"):
        assert_no_lookahead(next_value, PRICES)
    payload = check(next_value, PRICES, name="label").to_dict()
    assert payload["name"] == "label"
    assert payload["ok"] is False
    assert payload["leaks"][0]["lookahead"] == 1


def test_function_mutating_row_dicts_is_not_a_false_leak() -> None:
    rows = [{"close": p} for p in PRICES]

    def doubling(data: list[dict[str, float]]) -> list[float]:
        for row in data:
            row["close"] *= 2
        return [row["close"] for row in data]

    assert check(doubling, rows).ok
    assert rows[0]["close"] == PRICES[0]
