"""Performance and risk metrics computation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stock_loop_lab.utils import annualization_factor


@dataclass
class Metrics:
    """Performance metrics for a backtest run."""

    total_return: float = 0.0
    cagr: float = 0.0
    annualized_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    avg_daily_return: float = 0.0
    best_day: float = 0.0
    worst_day: float = 0.0
    exposure: float = 0.0
    turnover: float = 0.0
    num_trades: int = 0
    errors: list[str] = field(default_factory=list)


def compute_metrics(
    equity_curve: pd.Series,
    positions: pd.Series | None = None,
    trades: list | None = None,
    risk_free_rate: float = 0.02,
    trading_days_per_year: float = 252.0,
) -> Metrics:
    """Compute comprehensive performance and risk metrics.

    Args:
        equity_curve: Daily portfolio value.
        positions: Optional daily position size (for exposure/turnover).
        trades: Optional list of Trade objects.
        risk_free_rate: Annual risk-free rate (decimal).
        trading_days_per_year: Number of trading days per year.

    Returns:
        Metrics dataclass.
    """
    m = Metrics()
    ec = equity_curve.dropna()

    if len(ec) < 2:
        m.errors.append("Insufficient data: fewer than 2 equity points")
        return m

    start_val = ec.iloc[0]
    end_val = ec.iloc[-1]

    if start_val <= 0:
        m.errors.append("Starting equity is zero or negative")
        return m

    # Total return
    m.total_return = float((end_val / start_val) - 1)

    # Daily returns
    daily_returns = ec.pct_change().dropna()
    if len(daily_returns) < 2:
        m.errors.append("Insufficient daily returns")
        return m

    m.avg_daily_return = float(daily_returns.mean())
    daily_std = float(daily_returns.std())

    # Best / worst day
    m.best_day = float(daily_returns.max())
    m.worst_day = float(daily_returns.min())

    # CAGR
    ann_factor = annualization_factor(ec.index)
    years = max(len(ec) / ann_factor, 1 / ann_factor)
    m.cagr = float((end_val / start_val) ** (1 / years) - 1) if years > 0 else 0.0

    # Annualized volatility
    m.annualized_volatility = float(daily_std * np.sqrt(ann_factor)) if daily_std > 0 else 0.0

    # Sharpe ratio
    excess = m.cagr - risk_free_rate
    m.sharpe_ratio = float(excess / m.annualized_volatility) if m.annualized_volatility > 0 else 0.0

    # Sortino ratio
    downside_returns = daily_returns[daily_returns < 0]
    if len(downside_returns) > 0:
        downside_std = float(downside_returns.std()) * np.sqrt(ann_factor)
        m.sortino_ratio = float(excess / downside_std) if downside_std > 0 else 0.0
    else:
        m.sortino_ratio = 0.0

    # Max drawdown
    running_max = ec.expanding().max()
    drawdowns = (ec / running_max) - 1
    m.max_drawdown = float(drawdowns.min())

    # Calmar ratio
    m.calmar_ratio = float(m.cagr / abs(m.max_drawdown)) if abs(m.max_drawdown) > 0 else 0.0

    # Exposure
    if positions is not None:
        pos_aligned = positions.reindex(ec.index).ffill().fillna(0)
        m.exposure = float((pos_aligned > 0).mean())
    else:
        m.exposure = 1.0

    # Turnover
    if positions is not None and len(positions) > 1:
        pos_changes = positions.diff().abs().sum()
        avg_pos = positions.abs().mean()
        m.turnover = float(pos_changes / (2 * avg_pos)) if avg_pos > 0 else 0.0

    # Trades
    if trades is not None:
        m.num_trades = len(trades)
        if len(trades) > 0:
            wins = sum(1 for t in trades if t.return_after_cost_pct > 0)
            m.win_rate = float(wins / len(trades))

    return m


def metrics_to_dict(m: Metrics) -> dict:
    """Convert Metrics to a flat dictionary for serialization."""
    return {
        "total_return": round(m.total_return, 6),
        "cagr": round(m.cagr, 6),
        "annualized_volatility": round(m.annualized_volatility, 6),
        "sharpe_ratio": round(m.sharpe_ratio, 4),
        "sortino_ratio": round(m.sortino_ratio, 4),
        "max_drawdown": round(m.max_drawdown, 6),
        "calmar_ratio": round(m.calmar_ratio, 4),
        "win_rate": round(m.win_rate, 4),
        "avg_daily_return": round(m.avg_daily_return, 8),
        "best_day": round(m.best_day, 6),
        "worst_day": round(m.worst_day, 6),
        "exposure": round(m.exposure, 4),
        "turnover": round(m.turnover, 4),
        "num_trades": m.num_trades,
        "errors": m.errors,
    }
