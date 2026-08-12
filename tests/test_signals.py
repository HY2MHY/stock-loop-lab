"""Tests for the daily signal check (momentum + panic/bounce volume rule)."""

import numpy as np
import pandas as pd

from stock_loop_lab.signals import (
    check_ticker,
    format_volume_check,
    market_score,
    risk_quadrant,
    stock_state,
    suggest_action,
)


def _df(close, volume) -> pd.DataFrame:
    n = len(close)
    idx = pd.date_range("2026-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": np.asarray(close, dtype=float),
            "Volume": np.asarray(volume, dtype=float),
        },
        index=idx,
    )


def _crash_bounce_df(panic_vol: float, bounce_vol: float):
    """crash days 40-47, loud bounce 48-54, plateau at 105 afterwards."""
    n = 60
    close = np.full(n, 100.0)
    close[40:48] = np.linspace(100, 80, 8)   # crash
    close[48:55] = np.linspace(80, 105, 7)   # strong bounce
    close[55:] = 105.0                        # hold at the high (no fake drop)
    volume = np.full(n, 1_000_000.0)
    volume[47] = panic_vol   # last crash day = the min-return day in tail(15)
    volume[49] = bounce_vol  # loud bounce day
    return _df(close, volume)


class TestPanicBounceRule:
    def test_bounce_volume_higher_confirms_reversal(self):
        """Bounce on expanding volume (> panic day's 量比) -> reversal_confirmed."""
        vc = check_ticker(_crash_bounce_df(2_000_000.0, 2_500_000.0), ticker="TEST", scan_days=15)
        assert vc.panic_volume == 2_000_000.0
        assert vc.bounce_volume == 2_500_000.0
        assert vc.reversal_confirmed

    def test_bounce_volume_lower_not_confirmed(self):
        """Bounce on weaker volume than panic day -> NOT a reversal."""
        vc = check_ticker(_crash_bounce_df(2_500_000.0, 1_500_000.0), ticker="TEST", scan_days=15)
        assert not vc.reversal_confirmed
        assert vc.ratio_bounce_over_panic < 1.0

    def test_signal_reflects_20day_momentum(self):
        n = 60
        close = np.full(n, 100.0)
        close[40:] = np.linspace(100, 90, n - 40)  # declining
        vc = check_ticker(_df(close, np.full(n, 1_000_000.0)), ticker="TEST")
        assert vc.signal == "空仓"

        close2 = np.full(n, 100.0)
        close2[40:] = np.linspace(100, 120, n - 40)  # rising >10%
        vc2 = check_ticker(_df(close2, np.full(n, 1_000_000.0)), ticker="TEST")
        assert vc2.signal == "持仓"

    def test_format_contains_key_numbers(self):
        vc = check_ticker(_crash_bounce_df(2_500_000.0, 1_500_000.0), ticker="TEST", scan_days=15)
        text = format_volume_check(vc)
        assert "恐慌日" in text
        assert "反弹日" in text
        assert "✗ 未确认" in text


def _trend_df(up: bool = True) -> pd.DataFrame:
    """Steady uptrend then a drawdown — OHLCV with High/Low for tests."""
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


class TestMarketScore:
    def test_uptrend_scores_high(self):
        df = _trend_df(up=True)
        # 末尾改为强劲上涨（原序列末尾是回撤段）
        last = df["Close"].iloc[-26]
        df.loc[df.index[-25:], "Close"] = np.linspace(last, last * 1.25, 25)
        df.loc[df.index[-25:], "High"] = df["Close"].iloc[-25:] * 1.002
        df.loc[df.index[-25:], "Low"] = df["Close"].iloc[-25:] * 0.998
        score, conds = market_score(df)
        assert conds["close_above_ema20"]
        assert conds["ema20_slope_5d_positive"]
        assert score >= 2

    def test_crash_scores_low(self):
        df = _trend_df(up=True)
        # 把最后 15 天改成暴跌
        df.loc[df.index[-15:], "Close"] = np.linspace(df["Close"].iloc[-16], df["Close"].iloc[-16] * 0.7, 15)
        score, conds = market_score(df)
        assert not conds["close_above_ema20"]
        assert score <= 2


class TestRiskQuadrant:
    def test_four_quadrants(self):
        assert risk_quadrant(4, 4) == "RISK_ON_CONFIRMED"
        assert risk_quadrant(1, 4) == "SECTOR_BOUNCE"
        assert risk_quadrant(4, 1) == "BROAD_REPAIR_SEMI_WEAK"
        assert risk_quadrant(1, 2) == "RISK_OFF"
        assert risk_quadrant(3, 2) == "BROAD_REPAIR_SEMI_WEAK"  # 强=≥3 边界


class TestStockState:
    def test_capitulation(self):
        df = _trend_df(up=True)
        close = df["Close"].values.copy()
        close[-6:] = np.linspace(close[-7], close[-7] * 0.7, 6)  # 5日跌 30%
        df.loc[df.index[-6:], "Close"] = close[-6:]
        df.loc[df.index[-1], "Low"] = df["Close"].iloc[-1] * 0.999
        df.loc[df.index[-1], "Volume"] = df["Volume"].mean() * 1.5  # 放量
        assert stock_state(df) == "CAPITULATION"

    def test_reversal_confirmed_after_candidate(self):
        df = _trend_df(up=True)
        base = df["High"].iloc[-7:-2].max()  # 昨日之前 5 日高点
        # 昨日：突破 + 放量 + 收盘在区间上部（候选）
        df.loc[df.index[-2], "High"] = base * 1.06
        df.loc[df.index[-2], "Close"] = base * 1.05
        df.loc[df.index[-2], "Low"] = base * 1.02
        df.loc[df.index[-2], "Volume"] = df["Volume"].mean() * 1.5
        # 今日：收盘站上昨日突破位（确认）
        df.loc[df.index[-1], "High"] = base * 1.09
        df.loc[df.index[-1], "Close"] = base * 1.08
        df.loc[df.index[-1], "Low"] = base * 1.05
        df.loc[df.index[-1], "Volume"] = df["Volume"].mean() * 1.5
        assert stock_state(df) == "REVERSAL_CONFIRMED"


class TestSuggestAction:
    def test_probe_on_confirmed_reversal(self):
        assert suggest_action("空仓", "REVERSAL_CONFIRMED", "RISK_ON_CONFIRMED", held=False) == "PROBE_25"

    def test_no_probe_in_risk_off(self):
        assert suggest_action("空仓", "REVERSAL_CONFIRMED", "RISK_OFF", held=False) == "HOLD"

    def test_reduce_in_risk_off_when_held(self):
        assert suggest_action("持仓", "TREND（动量主导）", "RISK_OFF", held=True) == "REDUCE_25"

    def test_reduce_50_on_capitulation(self):
        assert suggest_action("持仓", "CAPITULATION", "RISK_ON_CONFIRMED", held=True) == "REDUCE_50"

    def test_reduce_50_on_broken_momentum(self):
        assert suggest_action("空仓", "OVERSOLD_BOUNCE", "SECTOR_BOUNCE", held=True) == "REDUCE_50"

    def test_add_only_when_on_and_not_full(self):
        assert suggest_action("持仓", "REPAIR", "RISK_ON_CONFIRMED", held=True, can_add=True) == "ADD_25"
        assert suggest_action("持仓", "REPAIR", "RISK_ON_CONFIRMED", held=True, can_add=False) == "HOLD"

    def test_hold_in_sector_bounce(self):
        assert suggest_action("持仓", "REPAIR", "SECTOR_BOUNCE", held=True) == "HOLD"
