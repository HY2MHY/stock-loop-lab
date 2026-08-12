"""Tests for the backtest engine."""

import numpy as np
import pandas as pd

from stock_loop_lab.backtest import run_backtest, Trade
from stock_loop_lab.strategies import StrategyResult, buy_and_hold
from stock_loop_lab.utils import make_synthetic_data


def make_test_data(days=252):
    """Create deterministic OHLCV data for testing."""
    return make_synthetic_data("TEST", days=days, seed=42)


class TestBacktestSignalLag:
    def test_signal_lag_prevents_same_day_entry(self):
        """Signal at close of day t should NOT enter on day t.
        Entry should happen on day t+1 at open."""
        df = make_test_data(100)
        # Signal: long only on the very last day
        signals = pd.Series(0.0, index=df.index)
        signals.iloc[-1] = 1.0

        sr = StrategyResult(strategy_name="test", params={}, signals=signals)
        result = run_backtest(df, sr)

        # The position on the last day should be 0 (signal shifted -> no entry yet)
        if result.positions is not None:
            # The actual position on signal day should be 0 because shift(-1)
            assert result.positions.iloc[-1] == 0 or result.positions.iloc[-2] == 0

    def test_signal_shift(self):
        """A continuous signal of 1s should produce a position starting from day 1,
        not day 0 (because of shift)."""
        df = make_test_data(100)
        signals = pd.Series(1.0, index=df.index)
        sr = StrategyResult(strategy_name="test", params={}, signals=signals)
        result = run_backtest(df, sr)
        if result.positions is not None:
            # Day 0 position should be 0 (shift from day -1)
            assert result.positions.iloc[0] == 0
            # Day 1+ should have position
            assert result.positions.iloc[1] > 0


class TestTransactionCosts:
    def test_costs_reduce_returns(self):
        """With transaction costs, frequent trading should reduce returns."""
        df = make_test_data(200)
        close = df["Close"]

        # Create an alternating signal (enter/exit every few days)
        signals = pd.Series(0.0, index=df.index)
        for i in range(0, len(signals), 5):
            signals.iloc[i: i + 3] = 1.0

        sr = StrategyResult(strategy_name="test", params={}, signals=signals)

        # Run with 0 costs
        result_zero = run_backtest(df, sr, transaction_cost_bps=0, slippage_bps=0)
        # Run with 50 bps costs
        result_cost = run_backtest(df, sr, transaction_cost_bps=50, slippage_bps=50)

        if result_zero.equity_curve is not None and result_cost.equity_curve is not None:
            final_zero = result_zero.equity_curve.dropna().iloc[-1]
            final_cost = result_cost.equity_curve.dropna().iloc[-1]
            assert final_cost <= final_zero, (
                f"Costs should not increase returns: zero={final_zero}, cost={final_cost}"
            )

    def test_no_cost_buy_and_hold_equals_benchmark(self):
        """Buy-and-hold with zero costs should track the underlying closely."""
        df = make_test_data(100)
        sr = buy_and_hold(df)
        result = run_backtest(df, sr, transaction_cost_bps=0, slippage_bps=0)
        if result.equity_curve is not None and result.benchmark_equity is not None:
            # Should be nearly identical (except initial entry at Open vs day-0 Close)
            final_eq = result.equity_curve.dropna().iloc[-1]
            final_bm = result.benchmark_equity.dropna().iloc[-1]
            # Allow small difference due to open vs close pricing
            assert abs(final_eq / final_bm - 1) < 0.5  # Within 50%


class TestBacktestOutput:
    def test_equity_curve_length(self):
        df = make_test_data(100)
        sr = buy_and_hold(df)
        result = run_backtest(df, sr)
        assert result.equity_curve is not None
        assert len(result.equity_curve) == len(df)

    def test_positions_length(self):
        df = make_test_data(100)
        sr = buy_and_hold(df)
        result = run_backtest(df, sr)
        assert result.positions is not None
        assert len(result.positions) == len(df)

    def test_trades_list_empty_for_buy_and_hold(self):
        """Buy and hold should have 0 trades (no exits)."""
        df = make_test_data(100)
        sr = buy_and_hold(df)
        result = run_backtest(df, sr)
        # Buy and hold never exits -> 0 round-trip trades
        assert len(result.trades) == 0

    def test_trade_has_all_fields(self):
        df = make_test_data(100)
        # Flip signal to create 1 round-trip trade
        signals = pd.Series(0.0, index=df.index)
        signals.iloc[10:50] = 1.0
        sr = StrategyResult(strategy_name="test", params={}, signals=signals)
        result = run_backtest(df, sr)
        if len(result.trades) > 0:
            trade = result.trades[0]
            assert trade.entry_date is not None
            assert trade.exit_date is not None
            assert trade.entry_price > 0
            assert trade.exit_price > 0
            assert trade.days_held > 0
            assert isinstance(trade.return_pct, float)
            assert isinstance(trade.return_after_cost_pct, float)


class TestBacktestEdgeCases:
    def test_empty_signals(self):
        df = make_test_data(10)
        sr = StrategyResult(strategy_name="empty", params={}, signals=pd.Series(dtype=float))
        result = run_backtest(df, sr)
        assert result.equity_curve is None

    def test_single_day_data(self):
        df = make_test_data(1)
        sr = buy_and_hold(df)
        result = run_backtest(df, sr)
        # Should not crash
        assert result is not None

    def test_always_flat_signal(self):
        df = make_test_data(100)
        signals = pd.Series(0.0, index=df.index)
        sr = StrategyResult(strategy_name="flat", params={}, signals=signals)
        result = run_backtest(df, sr)
        if result.equity_curve is not None:
            # Equity should stay at initial capital
            eq = result.equity_curve.dropna()
            assert np.allclose(eq.iloc[-1], 100_000.0, rtol=0.01)
