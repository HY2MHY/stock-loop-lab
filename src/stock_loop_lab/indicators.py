"""Technical indicator computations.

All functions avoid look-ahead bias: each value at time t only uses data
available up to and including time t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average. No look-ahead bias."""
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    """Exponential Moving Average. No look-ahead bias."""
    return series.ewm(span=window, min_periods=window, adjust=False).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index.

    Uses Wilder's smoothing method. No look-ahead bias.
    Returns values in [0, 100].
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_vals = 100.0 - (100.0 / (1.0 + rs))
    return rsi_vals.clip(0, 100)


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD indicator.

    Returns DataFrame with columns: macd_line, signal_line, histogram.
    No look-ahead bias.
    """
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {"macd_line": macd_line, "signal_line": signal_line, "histogram": histogram},
        index=close.index,
    )


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average True Range — volatility approximation.

    Uses the simplified high-low range for efficiency.
    No look-ahead bias.
    """
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.rolling(window=window, min_periods=window).mean()


def rolling_volatility(
    returns: pd.Series,
    window: int = 20,
    annualize: bool = False,
    trading_days: int = 252,
) -> pd.Series:
    """Rolling standard deviation of returns. No look-ahead bias."""
    vol = returns.rolling(window=window, min_periods=window).std()
    if annualize:
        vol = vol * np.sqrt(trading_days)
    return vol


def rolling_momentum(close: pd.Series, window: int = 60) -> pd.Series:
    """Rolling n-day momentum: (close[t] / close[t-window]) - 1. No look-ahead bias."""
    return close / close.shift(window) - 1


def rolling_max_drawdown(close: pd.Series, window: Optional[int] = None) -> pd.Series:
    """Rolling maximum drawdown from a running peak. No look-ahead bias.

    If window is None, computes from the cumulative maximum over the full series.
    """
    running_max = close.expanding().max() if window is None else close.rolling(window=window, min_periods=1).max()
    return close / running_max - 1


def compute_fast_slow_indicators(
    close: pd.Series,
) -> dict[str, pd.Series]:
    """Pre-compute frequently-used indicator variants for strategy use.

    Returns a dict of pre-computed series:
        sma_10, sma_20, sma_50, sma_100, sma_200
        rsi_10, rsi_14, rsi_21
        mom_20, mom_60, mom_120
        vol_20, vol_60
    """
    indicators: dict[str, pd.Series] = {}

    for w in [10, 20, 50, 100, 200]:
        indicators[f"sma_{w}"] = sma(close, w)

    for w in [10, 14, 21]:
        indicators[f"rsi_{w}"] = rsi(close, w)

    rets = close.pct_change()
    for w in [20, 60, 120]:
        indicators[f"mom_{w}"] = rolling_momentum(close, w)

    for w in [20, 60]:
        indicators[f"vol_{w}"] = rolling_volatility(rets, w)

    return indicators
