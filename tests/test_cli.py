import json
from pathlib import Path

import pytest

from lookahead_check.cli import main

ROOT = Path(__file__).resolve().parents[1]
FEATURES = str(ROOT / "examples" / "features.py")
PRICES = str(ROOT / "examples" / "prices.csv")

ROW_FEATURES = """
def trailing_range(rows):
    return [max(r["high"] for r in rows[max(0, i - 4): i + 1]) - rows[i]["low"]
            for i in range(len(rows))]

def tomorrow_close(rows):
    return [r["close"] for r in rows[1:]] + [None]
"""


def test_clean_functions_exit_zero(capsys: pytest.CaptureFixture[str]) -> None:
    targets = [f"{FEATURES}:{name}" for name in ("sma", "rsi", "rolling_zscore")]
    assert main([*targets, "--data", PRICES]) == 0
    out = capsys.readouterr().out
    assert out.count("PASS") == 3
    assert "0 of 3 function(s) read future data" in out


def test_leaky_functions_exit_one_with_horizon(capsys: pytest.CaptureFixture[str]) -> None:
    targets = [f"{FEATURES}:{name}" for name in ("smoothed", "pivot_high", "zscore")]
    assert main([*targets, "--data", PRICES, "--index-col", "date"]) == 1
    out = capsys.readouterr().out
    assert out.count("FAIL") == 3
    assert "value: reads at least 2 rows ahead" in out
    assert "value: reads at least 3 rows ahead" in out


def test_json_reports_leaking_column_only(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([f"{FEATURES}:feature_frame", "--data", PRICES, "--json"]) == 1
    (report,) = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["lookahead"] == 1
    assert {leak["column"] for leak in report["leaks"]} == {"next_return"}


def test_rows_loader_works_without_pandas(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "rowfeat.py"
    module.write_text(ROW_FEATURES, encoding="utf-8")
    assert main([f"{module}:trailing_range", "--data", PRICES, "--loader", "rows"]) == 0
    assert main([f"{module}:tomorrow_close", "--data", PRICES, "--loader", "rows"]) == 1
    assert "reads at least 1 row ahead" in capsys.readouterr().out


def test_module_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "mymod.py").write_text(ROW_FEATURES, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(["mymod:trailing_range", "--data", PRICES, "--loader", "rows"]) == 0


@pytest.mark.parametrize(
    ("target", "data", "message"),
    [
        ("no_colon", PRICES, "expected FILE.py:FUNCTION"),
        ("missing.py:f", PRICES, "file not found"),
        (f"{FEATURES}:nope", PRICES, "no function named 'nope'"),
        ("not_a_real_module_xyz:f", PRICES, "cannot import"),
        (f"{FEATURES}:sma", "missing.csv", "missing.csv: file not found"),
    ],
)
def test_usage_errors_exit_two(
    target: str, data: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([target, "--data", data]) == 2
    assert message in capsys.readouterr().err


def test_row_dropping_function_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "dropper.py"
    module.write_text("def f(df):\n    return df['close'].rolling(5).mean().dropna()\n", "utf-8")
    assert main([f"{module}:f", "--data", PRICES]) == 2
    assert "must line up one-to-one" in capsys.readouterr().err


def test_crash_in_user_function_exits_two_not_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "broken.py"
    module.write_text("def f(df):\n    return df['no_such_column']\n", "utf-8")
    assert main([f"{module}:f", "--data", PRICES]) == 2
    assert "KeyError" in capsys.readouterr().err
    assert main([f"{FEATURES}:sma", "--data", PRICES, "--index-col", "bogus"]) == 2


def test_target_file_can_import_its_neighbours(tmp_path: Path) -> None:
    (tmp_path / "helper_abc.py").write_text(
        "def last(rows):\n    return rows[-1]['close']\n", "utf-8"
    )
    (tmp_path / "feat.py").write_text(
        "from helper_abc import last\n\n"
        "def f(rows):\n    return [last(rows[: i + 1]) for i in range(len(rows))]\n",
        "utf-8",
    )
    assert main([f"{tmp_path / 'feat.py'}:f", "--data", PRICES, "--loader", "rows"]) == 0
