"""Example pandas features: three honest ones and four that read the future.

Run from the repository root:

    lookahead-check examples/features.py:sma examples/features.py:zscore --data examples/prices.csv
"""

import pandas as pd


def sma(df: pd.DataFrame) -> pd.Series:
    """Clean: trailing 20-bar average."""
    return df["close"].rolling(20).mean()


def rsi(df: pd.DataFrame) -> pd.Series:
    """Clean: Wilder RSI(14), built only from past bars."""
    change = df["close"].diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def rolling_zscore(df: pd.DataFrame) -> pd.Series:
    """Clean: z-score against the trailing 30 bars."""
    window = df["close"].rolling(30)
    return (df["close"] - window.mean()) / window.std()


def zscore(df: pd.DataFrame) -> pd.Series:
    """Leaks: the mean and standard deviation are taken over the whole sample."""
    return (df["close"] - df["close"].mean()) / df["close"].std()


def smoothed(df: pd.DataFrame) -> pd.Series:
    """Leaks: a centred window averages two bars from the future."""
    return df["close"].rolling(5, center=True).mean()


def pivot_high(df: pd.DataFrame) -> pd.Series:
    """Leaks: a pivot is only known three bars after it prints (the classic repaint)."""
    return df["high"] == df["high"].rolling(7, center=True).max()


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Leaks in one column only: the label was left in with the features."""
    return pd.DataFrame(
        {
            "sma_20": sma(df),
            "rsi_14": rsi(df),
            "next_return": df["close"].pct_change().shift(-1),
        }
    )
