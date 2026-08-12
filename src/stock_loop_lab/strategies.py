"""Strategy signal generators.

Each strategy takes a DataFrame of OHLCV data and returns a Series of position
signals (0 = out of market, 1 = long).

Signals generated at time t should enter on day t+1 to avoid look-ahead bias.
The backtest engine handles the 1-day lag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from stock_loop_lab.indicators import (
    ema,
    rsi,
    rolling_momentum,
    rolling_volatility,
    sma,
)


@dataclass
class StrategyResult:
    """The result of applying a strategy to a DataFrame.

    Attributes:
        strategy_name: Human-readable name.
        params: Parameters used (for tracking / reproduction).
        signals: pd.Series of 0/1 position signals, aligned with input index.
    """

    strategy_name: str
    params: dict = field(default_factory=dict)
    signals: Optional[pd.Series] = None


# ---------------------------------------------------------------------------
# Buy and Hold
# ---------------------------------------------------------------------------
def buy_and_hold(df: pd.DataFrame, **kwargs) -> StrategyResult:
    """Always long (1). The benchmark."""
    return StrategyResult(
        strategy_name="buy_and_hold",
        params={},
        signals=pd.Series(1.0, index=df.index),
    )


# ---------------------------------------------------------------------------
# SMA Crossover
# ---------------------------------------------------------------------------
def sma_crossover(
    df: pd.DataFrame,
    fast_window: int = 50,
    slow_window: int = 200,
    **kwargs,
) -> StrategyResult:
    """Long when fast SMA > slow SMA; flat otherwise."""
    close = df["Close"]
    fast_ma = sma(close, fast_window)
    slow_ma = sma(close, slow_window)
    signals = (fast_ma > slow_ma).astype(float)
    return StrategyResult(
        strategy_name="sma_crossover",
        params={"fast_window": fast_window, "slow_window": slow_window},
        signals=signals,
    )


# ---------------------------------------------------------------------------
# RSI Mean Reversion
# ---------------------------------------------------------------------------
def rsi_mean_reversion(
    df: pd.DataFrame,
    window: int = 14,
    oversold: int = 30,
    exit_level: int = 55,
    **kwargs,
) -> StrategyResult:
    """Long when RSI drops below oversold; exit when RSI rises above exit_level.

    Uses a stateful approach: enters on oversold, holds until exit signal.
    """
    close = df["Close"]
    rsi_vals = rsi(close, window)
    signals = pd.Series(0.0, index=df.index)
    in_position = False
    for i in range(len(signals)):
        if not in_position and rsi_vals.iloc[i] < oversold:
            in_position = True
        elif in_position and rsi_vals.iloc[i] > exit_level:
            in_position = False
        signals.iloc[i] = 1.0 if in_position else 0.0
    return StrategyResult(
        strategy_name="rsi_mean_reversion",
        params={"window": window, "oversold": oversold, "exit_level": exit_level},
        signals=signals,
    )


# ---------------------------------------------------------------------------
# Time-Series Momentum
# ---------------------------------------------------------------------------
def momentum(
    df: pd.DataFrame,
    lookback_window: int = 60,
    holding_filter: float = 0.0,
    **kwargs,
) -> StrategyResult:
    """Long when trailing n-day return > holding_filter; flat otherwise."""
    close = df["Close"]
    mom = rolling_momentum(close, lookback_window)
    signals = (mom > holding_filter).astype(float)
    return StrategyResult(
        strategy_name="momentum",
        params={"lookback_window": lookback_window, "holding_filter": holding_filter},
        signals=signals,
    )


# ---------------------------------------------------------------------------
# Volatility Filter
# ---------------------------------------------------------------------------
def volatility_filter(
    df: pd.DataFrame,
    sma_window: int = 200,
    volatility_window: int = 20,
    max_volatility: float = 0.25,
    **kwargs,
) -> StrategyResult:
    """Long when Close > SMA and trailing volatility < max_volatility.

    This is a defensive strategy that stays out during high-volatility regimes.
    """
    close = df["Close"]
    price_ok = close > sma(close, sma_window)
    rets = close.pct_change()
    vol = rolling_volatility(rets, volatility_window, annualize=True)
    vol_ok = vol < max_volatility
    signals = (price_ok & vol_ok).astype(float)
    return StrategyResult(
        strategy_name="volatility_filter",
        params={
            "sma_window": sma_window,
            "volatility_window": volatility_window,
            "max_volatility": max_volatility,
        },
        signals=signals,
    )


# ---------------------------------------------------------------------------
# RSI Mean Reversion with SMA Trend-Stop
# ---------------------------------------------------------------------------
def rsi_sma_stop(
    df: pd.DataFrame,
    window: int = 14,
    oversold: int = 30,
    exit_level: int = 55,
    sma_stop_window: int = 20,
    **kwargs,
) -> StrategyResult:
    """RSI mean reversion with a trend-stop exit.

    Long when RSI drops below oversold; exit when RSI rises above exit_level
    (take profit) OR close falls below the SMA stop (trend broken). The SMA
    stop is what a discretionary trader means by "跌破均线清仓".
    """
    close = df["Close"]
    rsi_vals = rsi(close, window)
    sma_stop = sma(close, sma_stop_window)
    signals = pd.Series(0.0, index=df.index)
    in_position = False
    for i in range(len(signals)):
        if not in_position and rsi_vals.iloc[i] < oversold:
            in_position = True
        elif in_position and (
            rsi_vals.iloc[i] > exit_level or close.iloc[i] < sma_stop.iloc[i]
        ):
            in_position = False
        signals.iloc[i] = 1.0 if in_position else 0.0
    return StrategyResult(
        strategy_name="rsi_sma_stop",
        params={
            "window": window,
            "oversold": oversold,
            "exit_level": exit_level,
            "sma_stop_window": sma_stop_window,
        },
        signals=signals,
    )


# ---------------------------------------------------------------------------
# Momentum with Volume-Surge Confirmation
# ---------------------------------------------------------------------------
def momentum_volume(
    df: pd.DataFrame,
    lookback_window: int = 20,
    holding_filter: float = 0.1,
    volume_ratio: float = 1.5,
    **kwargs,
) -> StrategyResult:
    """Momentum with volume-surge entry confirmation (放量确认).

    Enters long when the trailing n-day return > holding_filter AND today's
    volume is at least ``volume_ratio`` × the average volume over the lookback
    window — a breakout on expanding volume is treated as confirmed, a quiet
    drift-up is not chased. Exits when momentum breaks (trailing return
    drops back to <= holding_filter). Set ``volume_ratio`` <= 0 to disable the
    volume gate entirely (then identical to plain momentum).
    """
    close = df["Close"]
    mom = rolling_momentum(close, lookback_window)
    if volume_ratio > 0:
        vol = df["Volume"].astype(float)
        vol_avg = vol.rolling(lookback_window, min_periods=1).mean()
        vol_surge = vol > volume_ratio * vol_avg
    else:
        vol_surge = pd.Series(True, index=df.index)

    signals = pd.Series(0.0, index=df.index)
    in_position = False
    for i in range(len(signals)):
        if not in_position:
            if mom.iloc[i] > holding_filter and bool(vol_surge.iloc[i]):
                in_position = True
        elif mom.iloc[i] <= holding_filter:
            in_position = False
        signals.iloc[i] = 1.0 if in_position else 0.0
    return StrategyResult(
        strategy_name="momentum_volume",
        params={
            "lookback_window": lookback_window,
            "holding_filter": holding_filter,
            "volume_ratio": volume_ratio,
        },
        signals=signals,
    )


# ---------------------------------------------------------------------------
# EMA Stack (多头排列)
# ---------------------------------------------------------------------------
def ema_stack(
    df: pd.DataFrame,
    fast_window: int = 20,
    mid_window: int = 50,
    slow_window: int = 100,
    long_window: int = 200,
    **kwargs,
) -> StrategyResult:
    """Long when the EMA stack is in bullish order: fast > mid > slow > long.

    The classic multi-EMA trend filter (e.g. 20/50/100/200): every shorter
    EMA above every longer EMA = strong uptrend alignment; the moment the
    stack breaks (any two adjacent EMAs invert), stay flat.
    """
    close = df["Close"]
    e_fast = ema(close, fast_window)
    e_mid = ema(close, mid_window)
    e_slow = ema(close, slow_window)
    e_long = ema(close, long_window)
    signals = (
        (e_fast > e_mid) & (e_mid > e_slow) & (e_slow > e_long)
    ).astype(float)
    return StrategyResult(
        strategy_name="ema_stack",
        params={
            "fast_window": fast_window,
            "mid_window": mid_window,
            "slow_window": slow_window,
            "long_window": long_window,
        },
        signals=signals,
    )


# ---------------------------------------------------------------------------
# EMA / MA Golden Cross
# ---------------------------------------------------------------------------
def ema_crossover(
    df: pd.DataFrame,
    fast_window: int = 20,
    slow_window: int = 200,
    **kwargs,
) -> StrategyResult:
    """Long when the fast EMA is above the slow SMA; flat otherwise.

    The classic "金叉买入、死叉卖出" trend filter (e.g. EMA20 vs MA200).
    """
    close = df["Close"]
    fast = ema(close, fast_window)
    slow = sma(close, slow_window)
    signals = (fast > slow).astype(float)
    return StrategyResult(
        strategy_name="ema_crossover",
        params={"fast_window": fast_window, "slow_window": slow_window},
        signals=signals,
    )


# ---------------------------------------------------------------------------
# Strategy registry
# ---------------------------------------------------------------------------
STRATEGY_REGISTRY: dict[str, callable] = {
    "buy_and_hold": buy_and_hold,
    "sma_crossover": sma_crossover,
    "ema_crossover": ema_crossover,
    "rsi_mean_reversion": rsi_mean_reversion,
    "rsi_sma_stop": rsi_sma_stop,
    "momentum": momentum,
    "momentum_volume": momentum_volume,
    "ema_stack": ema_stack,
    "volatility_filter": volatility_filter,
}


def get_strategy(name: str) -> callable:
    """Look up a strategy function by name."""
    if name not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown strategy: {name}. Available: {list(STRATEGY_REGISTRY.keys())}")
    return STRATEGY_REGISTRY[name]
