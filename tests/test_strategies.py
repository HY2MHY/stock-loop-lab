"""Tests for strategy signal generators (focus: rsi_sma_stop, momentum_volume)."""

import numpy as np
import pandas as pd
import pytest

from stock_loop_lab.strategies import (
    ema_crossover,
    ema_stack,
    get_strategy,
    momentum,
    momentum_volume,
    rsi_sma_stop,
)


def _df_with_rsi_pattern() -> pd.DataFrame:
    """A crafted series: dips below oversold, then a spike up, then a crash.

    RSI(14) on this series: the sharp drawdown pushes RSI < 30 (entry), the
    rebound pushes RSI > 55 (RSI exit path), and a later collapse takes the
    close below SMA20 (SMA-stop exit path).
    """
    n = 120
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    close = np.full(n, 100.0)
    close[10:25] = np.linspace(100, 96, 15)      # gentle drift down
    close[25:40] = np.linspace(96, 92, 15)       # steeper drift down
    close[40:55] = np.linspace(92, 91.5, 15)     # bottom
    close[55:75] = np.linspace(91.5, 99, 20)     # strong rebound
    close[75:90] = np.linspace(99, 101, 15)      # mild up
    close[90:105] = np.linspace(101, 88, 15)     # sharp crash
    close[105:] = np.linspace(88, 90, n - 105)   # weak recovery
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": close,
            "Volume": np.full(n, 1_000_000.0),
        },
        index=idx,
    )


class TestRsiSmaStop:
    def test_registered(self):
        assert callable(get_strategy("rsi_sma_stop"))

    def test_enters_on_oversold_and_exits_on_rsi(self):
        df = _df_with_rsi_pattern()
        res = rsi_sma_stop(df, window=14, oversold=30, exit_level=55, sma_stop_window=20)
        sig = res.signals
        # Never short, never fractional
        assert set(sig.unique()).issubset({0.0, 1.0})
        # Entered at some point after the oversold zone (index 40-55)
        assert sig.iloc[40:55].any()
        # Exited via the RSI > 55 path during the rebound (before the crash):
        # exposure after the rebound must be lower than during the entry zone
        assert sig.iloc[60:75].sum() < sig.iloc[40:55].sum()

    def test_sma_stop_exits_before_crash(self):
        """The SMA stop must exit when close < SMA20 even if RSI is not high."""
        df = _df_with_rsi_pattern()
        res = rsi_sma_stop(df, window=14, oversold=30, exit_level=55, sma_stop_window=20)
        sig = res.signals
        # During the sharp crash (index 90-105), if still in, the SMA stop
        # forces exit within a few days. Position must be zero by the end.
        assert sig.iloc[-1] == 0.0
        # And the entry zone was active — the strategy actually traded
        assert sig.sum() > 0

    def test_params_recorded(self):
        df = _df_with_rsi_pattern()
        res = rsi_sma_stop(df, window=10, oversold=25, exit_level=60, sma_stop_window=30)
        assert res.strategy_name == "rsi_sma_stop"
        assert res.params == {
            "window": 10,
            "oversold": 25,
            "exit_level": 60,
            "sma_stop_window": 30,
        }


def _df_with_volume_pattern() -> pd.DataFrame:
    """Price drifts up then crashes; volume surges on the up-legs only."""
    n = 120
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    close = np.full(n, 100.0)
    close[20:60] = np.linspace(100, 125, 40)   # steady up-leg (quiet)
    close[60:80] = np.linspace(125, 160, 20)   # strong surge (loud)
    close[80:] = np.linspace(160, 120, n - 80)  # crash
    volume = np.full(n, 1_000_000.0)
    volume[20:60] = 800_000.0   # below average: quiet drift
    volume[60:80] = 3_000_000.0  # 3x average: loud breakout
    volume[80:] = 900_000.0
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": close,
            "Volume": volume,
        },
        index=idx,
    )


class TestMomentumVolume:
    def test_registered(self):
        assert callable(get_strategy("momentum_volume"))

    def test_volume_ratio_zero_equals_momentum(self):
        df = _df_with_volume_pattern()
        base = momentum(df, lookback_window=20, holding_filter=0.05)
        vol = momentum_volume(df, lookback_window=20, holding_filter=0.05, volume_ratio=0.0)
        assert (base.signals == vol.signals).all()

    def test_volume_gate_delays_entry_to_loud_breakout(self):
        """With a 2x gate, the quiet up-leg (days 20-60) must NOT trigger an
        entry — the position only starts on the loud breakout (days 60-80)."""
        df = _df_with_volume_pattern()
        res = momentum_volume(df, lookback_window=20, holding_filter=0.05, volume_ratio=2.0)
        sig = res.signals
        # No entry during the quiet up-leg
        assert sig.iloc[20:60].sum() == 0
        # Entered during/after the loud breakout zone
        assert sig.iloc[60:100].any()
        # Never short
        assert set(sig.unique()).issubset({0.0, 1.0})

    def test_params_recorded(self):
        df = _df_with_volume_pattern()
        res = momentum_volume(df, lookback_window=10, holding_filter=0.1, volume_ratio=1.5)
        assert res.strategy_name == "momentum_volume"
        assert res.params == {
            "lookback_window": 10,
            "holding_filter": 0.1,
            "volume_ratio": 1.5,
        }


class TestEmaStack:
    def test_registered(self):
        assert callable(get_strategy("ema_stack"))

    def test_long_in_uptrend_flat_after_break(self):
        df = _trend_df(up=True)
        res = ema_stack(df, fast_window=20, mid_window=50, slow_window=100, long_window=200)
        sig = res.signals
        assert set(sig.unique()).issubset({0.0, 1.0})
        # Long during the sustained uptrend (after EMA warm-up)
        assert sig.iloc[250:300].mean() > 0.5
        # Flat during/after the drawdown (stack breaks)
        assert sig.iloc[-20:].sum() < 10

    def test_flat_in_downtrend(self):
        df = _trend_df(up=False)
        res = ema_stack(df, fast_window=20, mid_window=50, slow_window=100, long_window=200)
        sig = res.signals
        # Nearly never long during the downtrend phase
        assert sig.iloc[50:250].sum() < 10

    def test_params_recorded(self):
        df = _trend_df(up=True)
        res = ema_stack(df, fast_window=10, mid_window=30, slow_window=60, long_window=120)
        assert res.strategy_name == "ema_stack"
        assert res.params == {
            "fast_window": 10,
            "mid_window": 30,
            "slow_window": 60,
            "long_window": 120,
        }


class TestEmaCrossover:
    def test_registered(self):
        assert callable(get_strategy("ema_crossover"))

    def test_long_when_fast_above_slow(self):
        df = _trend_df(True)
        res = ema_crossover(df, fast_window=20, slow_window=100)
        sig = res.signals
        assert set(sig.unique()).issubset({0.0, 1.0})
        # In during the sustained uptrend, out after the drawdown breaks it
        assert sig.iloc[250:300].mean() > 0.5
        assert sig.iloc[-20:].sum() < 10

    def test_params_recorded(self):
        df = _trend_df(True)
        res = ema_crossover(df, fast_window=20, slow_window=200)
        assert res.strategy_name == "ema_crossover"
        assert res.params == {"fast_window": 20, "slow_window": 200}


def _trend_df(up: bool) -> pd.DataFrame:
    """Steady uptrend then a crash (or the reverse) — module-level helper."""
    n = 400
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    close = np.full(n, 100.0)
    if up:
        close[:250] = np.linspace(100, 200, 250)
        close[250:] = np.linspace(200, 150, n - 250)
    else:
        close[:250] = np.linspace(200, 100, 250)
        close[250:] = np.linspace(100, 150, n - 250)
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": close,
            "Volume": np.full(n, 1_000_000.0),
        },
        index=idx,
    )
