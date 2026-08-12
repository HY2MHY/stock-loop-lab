"""Tests for performance metrics."""

import numpy as np
import pandas as pd

from stock_loop_lab.metrics import Metrics, compute_metrics


def make_equity_curve(start=100_000, n=252, trend=0.0003, vol=0.01, seed=42):
    """Generate a deterministic equity curve for testing."""
    rng = np.random.default_rng(seed)
    rets = trend + vol * rng.standard_normal(n)
    vals = start * np.cumprod(1 + rets)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(vals, index=dates, name="equity")


def make_deterministic_growth(start=100_000, n=252, daily_return=0.0005):
    """Generate a deterministic linear growth equity curve (no randomness)."""
    vals = start * np.cumprod([1 + daily_return] * n)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(vals, index=dates, name="equity")


class TestMetrics:
    def test_total_return_positive(self):
        ec = make_deterministic_growth(start=100_000, n=252, daily_return=0.0005)
        m = compute_metrics(ec)
        assert m.total_return > 0

    def test_total_return_negative(self):
        ec = make_equity_curve(start=100_000, n=252, trend=-0.001)
        m = compute_metrics(ec)
        assert m.total_return < 0

    def test_zero_volatility_handled(self):
        """Flat equity curve should not crash metrics."""
        ec = pd.Series([100.0] * 20, index=pd.date_range("2020-01-01", periods=20, freq="B"))
        m = compute_metrics(ec)
        assert m.total_return == 0.0
        assert m.annualized_volatility == 0.0
        # Sharpe should be 0 not NaN
        assert m.sharpe_ratio == 0.0

    def test_short_series_handled(self):
        """Very short series should return metrics with errors."""
        ec = pd.Series([100.0], index=pd.date_range("2020-01-01", periods=1, freq="B"))
        m = compute_metrics(ec)
        assert len(m.errors) > 0

    def test_best_worst_day(self):
        ec = pd.Series(
            [100.0, 110.0, 105.0, 95.0, 100.0],
            index=pd.date_range("2020-01-01", periods=5, freq="B"),
        )
        m = compute_metrics(ec)
        assert m.best_day > 0
        assert m.worst_day < 0

    def test_max_drawdown(self):
        ec = pd.Series(
            [100.0, 120.0, 80.0, 100.0, 110.0],
            index=pd.date_range("2020-01-01", periods=5, freq="B"),
        )
        m = compute_metrics(ec)
        # Peak 120, trough 80 => drawdown = 80/120 - 1 = -0.333
        assert abs(m.max_drawdown - (-1 / 3)) < 1e-4

    def test_win_rate(self):
        """Win rate should be between 0 and 1."""
        ec = make_equity_curve(start=100_000, n=252, trend=0.0005)
        m = compute_metrics(ec)
        assert 0 <= m.win_rate <= 1

    def test_cagr(self):
        """CAGR should be annualized."""
        ec = make_equity_curve(start=100_000, n=2 * 252, trend=0.0003)
        m = compute_metrics(ec)
        # Roughly trend * 252 ≈ 7.5% annual
        assert m.cagr > 0

    def test_sortino(self):
        # Use a deterministic but non-monotonic curve with positive overall trend
        # but some down days so downside deviation exists
        vals = [100.0, 101.0, 99.0, 102.0, 100.0, 103.0, 105.0, 104.0, 106.0, 108.0]
        dates = pd.date_range("2020-01-01", periods=len(vals), freq="B")
        ec = pd.Series(vals, index=dates)
        m = compute_metrics(ec)
        # Sortino should be positive when overall trend is up and some down days exist
        assert m.sortino_ratio > 0

    def test_exposure(self):
        ec = pd.Series([100.0, 101.0, 102.0], index=pd.date_range("2020-01-01", periods=3, freq="B"))
        positions = pd.Series([1.0, 0.0, 1.0], index=ec.index)
        m = compute_metrics(ec, positions=positions)
        assert m.exposure > 0

    def test_nan_handling(self):
        """NaN values in equity curve should be handled."""
        ec = pd.Series(
            [100.0, np.nan, 102.0, 103.0, 104.0],
            index=pd.date_range("2020-01-01", periods=5, freq="B"),
        )
        m = compute_metrics(ec)
        # Should not crash
        assert m is not None

    def test_metrics_to_dict(self):
        from stock_loop_lab.metrics import metrics_to_dict

        m = Metrics(
            total_return=0.15,
            cagr=0.10,
            annualized_volatility=0.20,
            sharpe_ratio=0.5,
            max_drawdown=-0.15,
        )
        d = metrics_to_dict(m)
        assert d["total_return"] == 0.15
        assert d["sharpe_ratio"] == 0.5
        assert d["errors"] == []
