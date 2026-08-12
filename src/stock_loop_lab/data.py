"""Data loading module: yfinance download or CSV fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from stock_loop_lab.utils import make_synthetic_data, validate_ohlcv

# Tickers that fell back to synthetic (random-walk) data during the current run.
# Populated by load_ticker_data; cleared via clear_synthetic_fallbacks() so the
# CLI can warn that results are NOT based on real market data.
synthetic_fallbacks: set[str] = set()


def clear_synthetic_fallbacks() -> None:
    """Reset the synthetic-fallback registry (call at the start of a run)."""
    synthetic_fallbacks.clear()


def download_ticker(
    ticker: str,
    start_date: str,
    end_date: Optional[str] = None,
    interval: str = "1d",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Download historical data for a single ticker via yfinance.

    Returns a DataFrame with columns: Open, High, Low, Close, Volume.
    Uses yfinance's auto_adjust to get adjusted prices.
    """
    # Lazy import to avoid requiring yfinance at module level for tests
    import yfinance as yf

    end = end_date if end_date else None
    t = yf.Ticker(ticker)
    df = t.history(start=start_date, end=end, interval=interval, auto_adjust=auto_adjust)

    if df.empty:
        raise ValueError(f"No data returned for ticker {ticker} from {start_date} to {end_date}")

    # yfinance returns columns: Open, High, Low, Close, Volume, Dividends, Stock Splits
    # Keep OHLCV only
    cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[[c for c in cols if c in df.columns]]

    return validate_ohlcv(df)


def load_from_csv(filepath: str | Path) -> pd.DataFrame:
    """Load OHLCV data from a CSV file.

    The CSV should have columns: Date, Open, High, Low, Close, Volume.
    Date column is parsed as the index.
    """
    fp = Path(filepath)
    if not fp.exists():
        raise FileNotFoundError(f"CSV file not found: {fp}")

    df = pd.read_csv(fp)
    return validate_ohlcv(df)


def load_ticker_data(
    ticker: str,
    start_date: str,
    end_date: Optional[str] = None,
    interval: str = "1d",
    csv_dir: Optional[str] = None,
    allow_synthetic_fallback: bool = True,
) -> pd.DataFrame:
    """Load data for a ticker, trying yfinance first, then CSV, then synthetic.

    Args:
        ticker: Stock ticker symbol.
        start_date: Start date string YYYY-MM-DD.
        end_date: End date string YYYY-MM-DD.
        interval: Data interval (1d, 1wk, 1mo).
        csv_dir: Directory to search for CSV files named {ticker}.csv.
        allow_synthetic_fallback: If True, generate synthetic data when
            all real-data sources fail.

    Returns:
        Validated OHLCV DataFrame.
    """
    # Strategy 1: yfinance
    try:
        return download_ticker(ticker, start_date, end_date, interval)
    except Exception as e:
        yf_error = str(e)

    # Strategy 2: CSV
    if csv_dir:
        csv_path = Path(csv_dir) / f"{ticker}.csv"
        if csv_path.exists():
            try:
                return load_from_csv(csv_path)
            except Exception:
                pass

    # Strategy 3: Synthetic fallback
    if allow_synthetic_fallback:
        try:
            start_dt = pd.Timestamp(start_date)
            if end_date:
                end_dt = pd.Timestamp(end_date)
            else:
                end_dt = pd.Timestamp.now()
            days = max(252, (end_dt - start_dt).days * 5 // 7)
            # Anchor the synthetic series at the requested start so the sliced
            # window is never empty (a 2020-anchored series can end before a
            # later request window).
            df = make_synthetic_data(
                ticker, days=days, seed=hash(ticker) % 2**31, start_date=start_date
            )
            synthetic_fallbacks.add(ticker)
            return df.loc[(df.index >= start_dt) & (df.index <= end_dt)]
        except Exception:
            pass

    raise RuntimeError(
        f"Failed to load data for {ticker}. "
        f"yfinance error: {yf_error}. "
        f"Place {ticker}.csv in {csv_dir or 'data/'} for CSV fallback."
    )


def compute_returns(df: pd.DataFrame) -> pd.Series:
    """Compute daily close-to-close log returns."""
    return np.log(df["Close"] / df["Close"].shift(1))


def compute_simple_returns(df: pd.DataFrame) -> pd.Series:
    """Compute daily close-to-close simple returns."""
    return df["Close"].pct_change()
