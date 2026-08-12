"""Backtest engine.

Long-only, daily bars, signal lag (t+1 entry), transaction costs, slippage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stock_loop_lab.strategies import StrategyResult


@dataclass
class Trade:
    """Record of a single round-trip trade."""

    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    return_pct: float
    return_after_cost_pct: float
    days_held: int


@dataclass
class BacktestResult:
    """Complete backtest output."""

    ticker: str
    strategy_name: str
    params: dict = field(default_factory=dict)
    equity_curve: pd.Series | None = None
    positions: pd.Series | None = None
    trades: list[Trade] = field(default_factory=list)
    benchmark_equity: pd.Series | None = None


def run_backtest(
    df: pd.DataFrame,
    strategy_result: StrategyResult,
    initial_capital: float = 100_000.0,
    transaction_cost_bps: float = 5.0,
    slippage_bps: float = 5.0,
    ticker: str = "UNKNOWN",
) -> BacktestResult:
    """Run a long-only backtest with signal lag, costs, and slippage.

    Key design decisions (avoid look-ahead bias):
    - Signal on day t determines position on day t+1.
    - Entry price is Open on day t+1.
    - Exit price is Open on day t+1 when signal flips to 0.
    - Transaction cost + slippage applied on each entry and exit.

    Args:
        df: OHLCV DataFrame sorted by date ascending.
        strategy_result: StrategyResult with signal Series.
        initial_capital: Starting portfolio value.
        transaction_cost_bps: Basis points cost per trade (entry + exit).
        slippage_bps: Basis points slippage per trade side.
        ticker: Ticker for labeling.

    Returns:
        BacktestResult with equity curve, positions, and trade list.
    """
    signals = strategy_result.signals
    if signals is None or len(signals) < 2:
        return BacktestResult(
            ticker=ticker,
            strategy_name=strategy_result.strategy_name,
            params=strategy_result.params,
        )

    # Align signals with OHLCV data
    common_idx = df.index.intersection(signals.index)
    if len(common_idx) < 2:
        return BacktestResult(
            ticker=ticker,
            strategy_name=strategy_result.strategy_name,
            params=strategy_result.params,
        )

    df_aligned = df.loc[common_idx]
    sig_aligned = signals.loc[common_idx]

    # Forward-fill to ensure no gaps
    sig_aligned = sig_aligned.ffill().fillna(0.0)

    # Shift signals: signal[t] -> position[t+1]
    shifted_signal = sig_aligned.shift(1).fillna(0.0).clip(0, 1)

    open_prices = df_aligned["Open"]
    close_prices = df_aligned["Close"]

    # Detect trades: changes in shifted_signal
    signal_diff = shifted_signal.diff().fillna(0.0)

    total_cost_ratio = (transaction_cost_bps + slippage_bps) / 10000.0

    capital = initial_capital
    position = 0.0
    trades: list[Trade] = []
    equity = pd.Series(np.nan, index=common_idx, dtype=float)
    positions = pd.Series(0.0, index=common_idx, dtype=float)

    entry_price = 0.0
    entry_date: pd.Timestamp | None = None

    for i, date in enumerate(common_idx):
        diff = signal_diff.iloc[i]
        pos = shifted_signal.iloc[i]

        if diff > 0.5:  # Entering position
            execution_price = open_prices.iloc[i] * (1 + total_cost_ratio)
            position = capital / execution_price
            entry_price = execution_price
            entry_date = date

        elif diff < -0.5 and position > 0:  # Exiting position
            execution_price = open_prices.iloc[i] * (1 - total_cost_ratio)
            capital = position * execution_price
            if entry_price > 0 and entry_date is not None:
                ret_pct = (execution_price / entry_price - 1) * 100
                ret_after = ret_pct - 2 * total_cost_ratio * 100
                days_held = (date - entry_date).days
                trades.append(
                    Trade(
                        entry_date=entry_date,
                        exit_date=date,
                        entry_price=entry_price,
                        exit_price=execution_price,
                        return_pct=ret_pct,
                        return_after_cost_pct=ret_after,
                        days_held=max(days_held, 1),
                    )
                )
            position = 0.0
            entry_price = 0.0
            entry_date = None

        if position > 0:
            mark_value = position * close_prices.iloc[i]
        else:
            mark_value = capital

        equity.iloc[i] = mark_value
        positions.iloc[i] = position

    # Handle open position at end: mark-to-market
    # (no forced exit — treat as holding)

    # Build benchmark: buy and hold the stock
    benchmark_equity = initial_capital * (close_prices / close_prices.iloc[0])

    return BacktestResult(
        ticker=ticker,
        strategy_name=strategy_result.strategy_name,
        params=strategy_result.params,
        equity_curve=equity,
        positions=positions,
        trades=trades,
        benchmark_equity=benchmark_equity,
    )
