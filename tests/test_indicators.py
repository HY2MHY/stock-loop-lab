"""Tests for technical indicators."""

import numpy as np
import pandas as pd
import pytest

from stock_loop_lab.indicators import (
    atr,
    ema,
    macd,
    rsi,
    rolling_momentum,
    rolling_volatility,
    sma,
)


class TestSMA:
    def test_sma_basic(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = sma(series, window=3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == 2.0  # (1+2+3)/3
        assert result.iloc[3] == 3.0  # (2+3+4)/3
        assert result.iloc[4] == 4.0  # (3+4+5)/3

    def test_sma_no_lookahead(self):
        """SMA[t] should not use data from t+1."""
        series = pd.Series([10.0, 20.0, 30.0, 999.0, 999.0])
        result = sma(series, window=3)
        # At index 2 (third value), only uses first 3 values
        assert result.iloc[2] == 20.0  # (10+20+30)/3, not affected by 999


class TestEMA:
    def test_ema_basic(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ema(series, window=3)
        assert not np.isnan(result.iloc[-1])

    def test_ema_no_lookahead(self):
        series = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
        result = ema(series, window=3)
        # Each value should only depend on current and past.
        # Skip NaN values (min_periods causes early NaNs).
        for i in range(3, len(series)):
            subset = series.iloc[: i + 1]
            ema_subset = ema(subset, window=3)
            rv = result.iloc[i]
            sv = ema_subset.iloc[i]
            if not np.isnan(rv) and not np.isnan(sv):
                assert abs(rv - sv) < 1e-10


class TestRSI:
    def test_rsi_bounds(self):
        """RSI should always be in [0, 100]."""
        series = pd.Series([10.0, 20.0, 5.0, 15.0, 30.0, 25.0, 20.0])
        result = rsi(series, window=2)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_rsi_extreme_up(self):
        """All up days should produce RSI near 100."""
        series = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0])
        result = rsi(series, window=3)
        valid = result.dropna()
        # RSI should be high (close to 100) for monotonic up
        assert (valid > 50).all()

    def test_rsi_extreme_down(self):
        """All down days should produce RSI near 0."""
        series = pd.Series([100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0])
        result = rsi(series, window=3)
        valid = result.dropna()
        assert (valid < 50).all()

    def test_rsi_no_lookahead(self):
        series = pd.Series([10.0, 12.0, 11.0, 13.0, 14.0, 10.0, 9.0])
        result = rsi(series, window=3)
        for i in range(4, len(series)):
            subset_rsi = rsi(series.iloc[: i + 1], window=3)
            assert abs(result.iloc[i] - subset_rsi.iloc[i]) < 1e-10

    def test_rsi_deterministic(self):
        """Same input should produce same output."""
        series = pd.Series([10.0, 20.0, 15.0, 25.0, 18.0])
        r1 = rsi(series, window=3)
        r2 = rsi(series.copy(), window=3)
        pd.testing.assert_series_equal(r1, r2)


class TestMACD:
    def test_macd_output_columns(self):
        close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
        result = macd(close)
        assert "macd_line" in result.columns
        assert "signal_line" in result.columns
        assert "histogram" in result.columns

    def test_macd_histogram(self):
        close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
        result = macd(close)
        # histogram = macd_line - signal_line
        hist = result["macd_line"] - result["signal_line"]
        pd.testing.assert_series_equal(result["histogram"], hist, check_names=False)


class TestATR:
    def test_atr_positive(self):
        df = pd.DataFrame({
            "High": [105.0, 106.0, 107.0],
            "Low": [95.0, 94.0, 93.0],
            "Close": [100.0, 101.0, 102.0],
        })
        result = atr(df, window=2)
        valid = result.dropna()
        assert (valid > 0).all()


class TestRollingVol:
    def test_rolling_vol_positive(self):
        rets = pd.Series([0.01, -0.02, 0.005, 0.03, -0.01, 0.02, 0.0])
        result = rolling_volatility(rets, window=3)
        valid = result.dropna()
        assert (valid >= 0).all()

    def test_rolling_vol_annualized(self):
        rets = pd.Series(np.random.randn(50) * 0.01)
        vol_daily = rolling_volatility(rets, window=10, annualize=False)
        vol_annual = rolling_volatility(rets, window=10, annualize=True)
        # Annualized should be ~sqrt(252) * daily
        ratio = vol_annual.dropna() / vol_daily.dropna()
        assert np.allclose(ratio, np.sqrt(252), rtol=0.01)


class TestRollingMomentum:
    def test_momentum_basic(self):
        close = pd.Series([100.0, 110.0, 105.0, 120.0, 130.0])
        mom = rolling_momentum(close, window=2)
        # t=2: 105/100 - 1 = 0.05
        assert abs(mom.iloc[2] - 0.05) < 1e-10
        # t=4: 130/105 - 1 = 0.238...
        assert abs(mom.iloc[4] - (130.0 / 105.0 - 1)) < 1e-10

    def test_momentum_no_lookahead(self):
        close = pd.Series([100.0, 101.0, 102.0, 1e6, 1e6])
        mom = rolling_momentum(close, window=2)
        # t=2 should use only first 3 values
        assert abs(mom.iloc[2] - (102.0 / 100.0 - 1)) < 1e-10
