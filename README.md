<div align="center">

<img src="docs/assets/logo.png" alt="Viprasol Tech logo" width="120" />

# lookahead-check

**Does your indicator know tomorrow's price? Find out before the backtest lies to you.**

_Built and maintained by [Viprasol Tech](https://viprasol.com) — Fintech Experts. Full-Stack Builders._

[![CI](https://img.shields.io/github/actions/workflow/status/Viprasol-Tech/lookahead-check/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Viprasol-Tech/lookahead-check/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-black?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen?style=flat-square)](pyproject.toml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230?style=flat-square)](https://github.com/astral-sh/ruff)
[![Telegram](https://img.shields.io/badge/Telegram-help-26A5E4?style=flat-square)](https://t.me/viprasol_help)

</div>

---

Look-ahead bias is the most common reason a backtest looks brilliant and the live account does not. A centred window, a `shift(-1)` left in by accident, a z-score normalised over the whole sample, a pivot that "repaints": each one quietly hands future prices to the strategy.

`lookahead-check` finds them with one simple test. A value at row `i` may only depend on rows `0..i`. So it deletes the later rows, recomputes your function, and compares. **Any earlier row that changes was reading the future**, and the tool tells you which column and how many rows ahead.

It is a typed Python library and a `lookahead-check` CLI with **zero dependencies**. It works on pandas DataFrames and Series, NumPy arrays and plain lists.

> ## ⚠️ Disclaimer
> This software is for **educational and research purposes only** and is **not financial advice**. A passing check is evidence, not proof (see [Limits](#-limits)). Use at your own risk.

## ✨ Features

- 🔮 **Catches the usual suspects:** `shift(-n)`, `rolling(center=True)`, full-sample `mean()`/`std()`/`min()`/`max()` scaling, pivots and zig-zags that repaint, labels left among the features.
- 📏 **Reports the reach:** "reads at least 3 rows ahead", not just pass or fail.
- 🧱 **Per-column results** for functions that return a DataFrame, so you see which feature leaks.
- 🐼 **Bring your own data type:** pandas, NumPy or lists. No dependency is imported unless your function uses it.
- 🧪 **`assert_no_lookahead`** for pytest, so a leak fails the build.
- 🚦 **CLI exit codes** for CI: `0` clean, `1` leak found, `2` could not run.
- 📄 **`--json`** output for dashboards and notebooks.
- 🛡️ **Safe on your data:** each run gets a deep copy, so a function that mutates its input cannot corrupt the check.
- 🎚️ **Float tolerance** (`--rtol`, `--atol`) so harmless rounding noise is not reported.

## 🚀 Quickstart

```bash
git clone https://github.com/Viprasol-Tech/lookahead-check.git
cd lookahead-check
python -m pip install ".[pandas]"
lookahead-check examples/features.py:sma examples/features.py:rsi examples/features.py:zscore examples/features.py:smoothed examples/features.py:pivot_high examples/features.py:feature_frame --data examples/prices.csv
```

```text
PASS  examples/features.py:sma
PASS  examples/features.py:rsi
FAIL  examples/features.py:zscore
      value: reads at least 159 rows ahead (159 of the first 159 rows changed once later rows were removed, from row 0)
FAIL  examples/features.py:smoothed
      value: reads at least 2 rows ahead (2 of the first 80 rows changed once later rows were removed, from row 78)
FAIL  examples/features.py:pivot_high
      value: reads at least 3 rows ahead (1 of the first 102 rows changed once later rows were removed, from row 99)
FAIL  examples/features.py:feature_frame
      next_return: reads at least 1 row ahead (1 of the first 80 rows changed once later rows were removed, from row 79)

4 of 6 function(s) read future data (160 rows, 8 cuts each)
```

The functions are in [examples/features.py](examples/features.py). The exit code is `1` because leaks were found.

More options:

```bash
lookahead-check examples/features.py:feature_frame --data examples/prices.csv --json --cuts 2
python -m lookahead_check examples/features.py:rolling_zscore --data examples/prices.csv --index-col date --cuts 20
```

A target is `FILE.py:FUNCTION` or `package.module:FUNCTION`. The function receives the CSV as a DataFrame (or, without pandas or with `--loader rows`, as a list of dict rows) and must return one value per input row.

## 🐍 Library use

```python
from lookahead_check import assert_no_lookahead, check


def centred(xs):
    return [sum(xs[max(0, i - 1) : i + 2]) for i in range(len(xs))]


report = check(centred, list(range(50)))
print(report.ok, report.lookahead)  # False 1

assert_no_lookahead(lambda xs: [sum(xs[: i + 1]) for i in range(len(xs))], list(range(50)))
```

In a test suite:

```python
def test_features_do_not_peek(prices):  # prices: your DataFrame fixture
    assert_no_lookahead(build_features, prices)
```

`check(func, data, cuts=None, n_cuts=8, rtol=1e-9, atol=1e-12)` returns a `Report` with `ok`, `lookahead`, `columns`, `leaks` and `to_dict()`.

## 📐 How it works

1. Run `func` on all `n` rows and keep the result.
2. For each cut `k` (by default 8 cuts spread over the second half, always including `n - 1`), run `func` on the first `k` rows only.
3. Compare rows `0..k-1` of the two results. NaN equals NaN; numbers are compared with a tolerance.
4. If row `i` differs, its value depended on a row at or after `k`, so the function reads at least `k - i` rows ahead. The largest such figure is reported.

Warm-up NaNs at the start of a rolling window are fine: they are the same in both runs.

## 🚧 Limits

- **A pass is evidence, not proof.** A leak only shows when the removed rows would have changed a value. A pivot that happens not to occur near any cut is missed. Cuts are spread over the second half of the data, so use more rows and raise `--cuts` for a stricter test, or pass your own `cuts=[...]` to `check()`.
- **The output must line up with the input**, one value per row. A function that calls `dropna()` is reported as an error; keep the warm-up NaNs.
- **Non-deterministic functions** (unseeded randomness) are reported as leaks, because their output changes between runs.
- It tests the function you hand it. Leaks elsewhere, such as fitting a scaler before the train/test split or filling orders at the signal bar's close, need other checks.

## 🗺️ Roadmap

- [ ] Align by index, so functions that drop rows can be checked
- [ ] Discover and check every function in a module
- [ ] pytest plugin with a `@no_lookahead` marker
- [ ] Polars support in the CLI loader

## 🤝 Contributing

Issues and PRs are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## 📬 Contact — Viprasol Tech Private Limited

- 🌐 Website: [viprasol.com](https://viprasol.com)
- ✉️ Email: [support@viprasol.com](mailto:support@viprasol.com)
- 💬 Telegram: [t.me/viprasol_help](https://t.me/viprasol_help) · 📱 WhatsApp: +91 96336 52112
- 🐙 GitHub: [@Viprasol-Tech](https://github.com/Viprasol-Tech) · 💼 [LinkedIn](https://www.linkedin.com/in/viprasol/) · 𝕏 [@viprasol](https://twitter.com/viprasol)

> *Viprasol Tech — fintech software, algorithmic trading systems, MT4/MT5 bots,
> AI voice agents, and B2B SaaS. Need a custom build? [Get in touch](mailto:support@viprasol.com).*

## 📄 License

[MIT](LICENSE) © 2025 Viprasol Tech Private Limited
