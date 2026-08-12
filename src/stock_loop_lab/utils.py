"""Utility functions for stock-loop-lab."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate OHLCV DataFrame columns and date ordering.

    Expected columns: Open, High, Low, Close, Volume (or lowercase variants).
    Also accepts 'Adj Close' column.
    """
    required = {"Open", "High", "Low", "Close", "Volume"}
    available = {c for c in required if c in df.columns}

    if available != required:
        # Try lowercase
        col_map = {c.lower(): c for c in df.columns}
        df_lower_required = {r.lower() for r in required}
        available_lower = {c.lower() for c in df.columns}
        missing = df_lower_required - available_lower
        if missing:
            raise ValueError(
                f"DataFrame missing required columns: {missing}. "
                f"Found columns: {list(df.columns)}"
            )
        # Rename lowercase -> title case
        reverse_map = {v.lower(): v for v in df.columns}
        rename = {}
        for req in required:
            for col in df.columns:
                if col.lower() == req.lower():
                    rename[col] = req
        df = df.rename(columns=rename)

    # Ensure index is datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")
        elif "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
        else:
            df.index = pd.to_datetime(df.index)

    df = df.sort_index()

    # Validate no date reversals
    if not df.index.is_monotonic_increasing:
        raise ValueError("Date index is not monotonically increasing")

    # Drop rows where Close is NaN
    df = df.dropna(subset=["Close"])

    return df


def log_loop_iteration(journal_path: str | Path, record: dict[str, Any]) -> None:
    """Append a loop-iteration record as a JSONL line."""
    jp = Path(journal_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    with open(jp, "a", encoding="utf-8") as f:  # utf-8: AI critiques may be Chinese
        f.write(json.dumps(record, default=str) + "\n")


def now_iso() -> str:
    """Return current time as ISO-format string."""
    return dt.datetime.now().isoformat()


def annualization_factor(index: pd.DatetimeIndex) -> float:
    """Estimate the annualization factor from a DatetimeIndex.

    Uses average trading days between observations.
    Returns ~252 for daily data.
    """
    if len(index) < 2:
        return 252.0
    diffs = (index[1:] - index[:-1]).mean()
    if hasattr(diffs, "total_seconds"):
        days = diffs.total_seconds() / 86400
    else:
        days = diffs.days
    if days <= 0:
        return 252.0
    return 252.0 / days


def make_synthetic_data(
    ticker: str = "TEST",
    days: int = 500,
    seed: int = 42,
    start_date: str = "2020-01-01",
) -> pd.DataFrame:
    """Generate deterministic synthetic price data for testing.

    Uses a seeded random walk with drift to produce realistic OHLCV data.
    The series starts at ``start_date`` so callers can generate data that
    covers an arbitrary requested window (important for the fallback path:
    a series anchored at 2020-01-01 can end before a later request window).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=days, freq="B")

    drift = 0.0003  # ~8% annual
    vol = 0.015  # daily vol

    returns = drift + vol * rng.standard_normal(days)
    close = 100.0 * np.exp(np.cumsum(returns))

    daily_range = close * vol * rng.uniform(0.3, 0.7, size=days)
    open_price = close * (1 + rng.uniform(-0.005, 0.005, size=days))
    high = np.maximum(open_price, close + daily_range * 0.5)
    low = np.minimum(open_price, close - daily_range * 0.5)
    volume = rng.integers(1_000_000, 10_000_000, size=days)

    return pd.DataFrame(
        {
            "Open": open_price,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


def resample_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure data is at daily frequency by forward-filling missing business days."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)
    all_dates = pd.date_range(df.index.min(), df.index.max(), freq="B")
    return df.reindex(all_dates).ffill()
