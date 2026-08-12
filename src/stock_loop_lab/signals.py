"""Daily signal check: momentum + panic/bounce volume + market regime + actions.

Implements the user's quant framework (v2.0.0):
- momentum signal: 20-day return vs +10% threshold.
- panic/bounce volume rule: a bounce only counts as a likely reversal when
  the bounce day's volume (relative to its 20-day average) EXCEEDS the panic
  day's volume.
- QQQ/SOXX joint scoring (0-5 each, 强 >= 3) -> risk quadrant.
- per-ticker market-state machine (5 states).
- allowed action enum: HOLD | REDUCE_25 | REDUCE_50 | EXIT | PROBE_25 | ADD_25.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from stock_loop_lab.indicators import ema


@dataclass
class VolumeCheck:
    """One ticker's current signal state and panic/bounce volume comparison."""

    ticker: str
    ret20: float = 0.0
    signal: str = "空仓"  # 持仓 / 空仓
    scan_days: int = 15
    panic_date: str = ""
    panic_ret: float = 0.0
    panic_volume: float = 0.0
    panic_ratio: float = 0.0
    bounce_date: str = ""
    bounce_ret: float = 0.0
    bounce_volume: float = 0.0
    bounce_ratio: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def ratio_bounce_over_panic(self) -> float:
        if self.panic_ratio > 0:
            return self.bounce_ratio / self.panic_ratio
        return 0.0

    @property
    def reversal_confirmed(self) -> bool:
        """User's rule: bounce volume (量比) must exceed panic volume (量比)."""
        return self.bounce_ratio > self.panic_ratio


def check_ticker(
    df: pd.DataFrame,
    ticker: str = "",
    lookback_window: int = 20,
    holding_filter: float = 0.1,
    scan_days: int = 15,
) -> VolumeCheck:
    """Analyze one ticker's daily data.

    - momentum signal: 20-day return vs holding_filter (持仓 if above).
    - panic day: the most negative day within the last `scan_days`.
    - bounce day: the most positive day within the last `scan_days`.
    - volumes compared as 量比 = volume / 20-day average volume.
    """
    close = df["Close"]
    if len(close) < lookback_window + 5:
        vc = VolumeCheck(ticker=ticker, scan_days=scan_days)
        vc.notes.append("数据不足")
        return vc

    ret20 = float(close.iloc[-1] / close.iloc[-1 - lookback_window] - 1)
    vc = VolumeCheck(ticker=ticker, ret20=ret20, scan_days=scan_days)
    vc.signal = "持仓" if ret20 > holding_filter else "空仓"

    window = df.tail(scan_days)
    rets = window["Close"].pct_change()
    if rets.dropna().empty:
        vc.notes.append("窗口内无价格变动")
        return vc

    vol_avg20 = df["Volume"].rolling(20, min_periods=1).mean()
    panic_idx = rets.idxmin()
    bounce_idx = rets.idxmax()

    def _ratio(idx: Any) -> float:
        avg = vol_avg20.loc[idx]
        return float(window.loc[idx, "Volume"] / avg) if avg > 0 else 0.0

    vc.panic_date = panic_idx.strftime("%Y-%m-%d")
    vc.panic_ret = float(rets.loc[panic_idx])
    vc.panic_volume = float(window.loc[panic_idx, "Volume"])
    vc.panic_ratio = _ratio(panic_idx)
    vc.bounce_date = bounce_idx.strftime("%Y-%m-%d")
    vc.bounce_ret = float(rets.loc[bounce_idx])
    vc.bounce_volume = float(window.loc[bounce_idx, "Volume"])
    vc.bounce_ratio = _ratio(bounce_idx)

    if vc.reversal_confirmed:
        vc.notes.append("反弹量 > 恐慌量：量能上倾向反转，等动量确认(20日涨幅>+10%)")
    else:
        vc.notes.append("反弹量 ≤ 恐慌量：量能未确认反转，视为反弹")
    return vc


def format_volume_check(vc: VolumeCheck) -> str:
    """One compact block per ticker for the CLI."""
    lines = [
        f"{vc.ticker:8s} 信号: {vc.signal}  (20日涨幅 {vc.ret20:+.1%}, 阈值 +10%)",
        f"{'':8s} 恐慌日 {vc.panic_date}: {vc.panic_volume:>13,.0f} 股 ({vc.panic_ratio:.2f}x, {vc.panic_ret:+.1%})",
        f"{'':8s} 反弹日 {vc.bounce_date}: {vc.bounce_volume:>13,.0f} 股 ({vc.bounce_ratio:.2f}x, {vc.bounce_ret:+.1%})",
        f"{'':8s} 反弹量/恐慌量 = {vc.ratio_bounce_over_panic:.2f}  →  {'✓ 量能确认反转倾向' if vc.reversal_confirmed else '✗ 未确认，只是反弹'}",
    ]
    for n in vc.notes:
        lines.append(f"{'':8s} {n}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 市场层：QQQ/SOXX 联合评分与风险象限（v2.0.0 规范）
# ---------------------------------------------------------------------------
def market_score(df: pd.DataFrame) -> tuple[int, dict]:
    """0-5 评分：EMA20上方 / EMA20斜率正 / 突破5日高点 / clv>=0.6 / rvol20>=1.2。

    与规范一致：rvol20 用滞后 1 期的 20 日均量（防泄漏）。
    """
    close = df["Close"]
    e20 = ema(close, 20)
    vol = df["Volume"]
    rvol20 = vol / vol.rolling(20, min_periods=1).mean().shift(1)
    clv = (close - df["Low"]) / (df["High"] - df["Low"] + 1e-9)
    conds = {
        "close_above_ema20": bool(close.iloc[-1] > e20.iloc[-1]),
        "ema20_slope_5d_positive": bool(e20.iloc[-1] > e20.iloc[-6]),
        "close_above_prior_5d_high": bool(close.iloc[-1] > df["High"].iloc[-6:-1].max()),
        "clv_ge_0.60": bool(clv.iloc[-1] >= 0.60),
        "rvol20_ge_1.20": bool(rvol20.iloc[-1] >= 1.20),
    }
    return sum(conds.values()), conds


RISK_QUADRANTS = {
    (True, True): "RISK_ON_CONFIRMED",
    (False, True): "SECTOR_BOUNCE",
    (True, False): "BROAD_REPAIR_SEMI_WEAK",
    (False, False): "RISK_OFF",
}


def risk_quadrant(qqq_score: int, soxx_score: int) -> str:
    """强 = 评分 >= 3。四象限 → 机器人状态。"""
    return RISK_QUADRANTS[(qqq_score >= 3, soxx_score >= 3)]


# ---------------------------------------------------------------------------
# 个股市场状态机（v2.0.0 五态）
# ---------------------------------------------------------------------------
def stock_state(df: pd.DataFrame) -> str:
    """识别 CAPITULATION / OVERSOLD_BOUNCE / REPAIR / REVERSAL_CANDIDATE /
    REVERSAL_CONFIRMED，均不满足时返回 "TREND（动量主导）"。

    规则（可计算版本，与规范同构）：
    - CAPITULATION: 5日跌幅>=15% 且 量比>=1.2 且 收盘贴近低点(clv<0.3)
    - OVERSOLD_BOUNCE: 近6日曾出现 -10%+ 下跌日，当前仍在 EMA20 下方，
      且近2日出现 +5%+ 反弹
    - REPAIR: 收复 EMA20 且出现更高低点（低点高于3日前低点）
    - REVERSAL_CANDIDATE: 收盘突破5日高点(至少0.1*ATR) 且 量比>=1.2
      且 clv>=0.6
    - REVERSAL_CONFIRMED: 昨日为候选，今日收盘守住突破位（>=昨日突破价）
    """
    close = df["Close"]
    if len(close) < 30:
        return "TREND（数据不足）"
    e20 = ema(close, 20)
    high, low = df["High"], df["Low"]
    vol = df["Volume"]
    rvol20 = vol / vol.rolling(20, min_periods=1).mean().shift(1)
    clv = (close - low) / (high - low + 1e-9)
    atr = (high - low).rolling(14).mean()

    # 顺序：更高级状态优先（反转确认 > 候选 > 投降 > 超跌反弹 > 修复）
    breakout = close.iloc[-1] > high.iloc[-6:-1].max() + 0.1 * atr.iloc[-1]
    if breakout and rvol20.iloc[-1] >= 1.2 and clv.iloc[-1] >= 0.6:
        if close.iloc[-2] > high.iloc[-7:-2].max() + 0.1 * atr.iloc[-2]:
            return "REVERSAL_CONFIRMED"
        return "REVERSAL_CANDIDATE"

    ret5 = close.iloc[-1] / close.iloc[-6] - 1
    if ret5 <= -0.15 and rvol20.iloc[-1] >= 1.2 and clv.iloc[-1] < 0.3:
        return "CAPITULATION"

    rets = close.pct_change()
    recent_crash = (rets.iloc[-6:-1] <= -0.10).any()
    ret2 = close.iloc[-1] / close.iloc[-3] - 1
    if recent_crash and close.iloc[-1] < e20.iloc[-1] and ret2 >= 0.05:
        return "OVERSOLD_BOUNCE"

    higher_low = low.iloc[-1] > low.iloc[-4]
    if close.iloc[-1] > e20.iloc[-1] and higher_low:
        return "REPAIR"

    return "TREND（动量主导）"


# ---------------------------------------------------------------------------
# 动作建议（v2.0.0 动作枚举，确定性映射）
# ---------------------------------------------------------------------------
ACTIONS = ("HOLD", "REDUCE_25", "REDUCE_50", "EXIT", "PROBE_25", "ADD_25")


def suggest_action(
    momentum_signal: str,  # 持仓 / 空仓
    state: str,
    quadrant: str,
    held: bool,
    can_add: bool = True,
) -> str:
    """把 (动量信号, 个股状态, 市场象限, 是否持仓) 映射到动作枚举。

    规则（文档化）：
    - 空仓 + REVERSAL_CONFIRMED + 市场非 RISK_OFF        -> PROBE_25
    - 持仓 + RISK_OFF                                    -> REDUCE_25
    - 持仓 + CAPITULATION                                -> REDUCE_50
    - 持仓 + 动量空仓（破位）+ 非修复态                   -> REDUCE_50
    - 持仓 + 动量持仓 + 市场 RISK_ON_CONFIRMED + 未满仓   -> ADD_25
    - 持仓 + 动量持仓 + 市场 SECTOR_BOUNCE               -> HOLD
    - 其他（含满仓时禁止加仓）                            -> HOLD
    """
    if not held:
        if state == "REVERSAL_CONFIRMED" and quadrant != "RISK_OFF":
            return "PROBE_25"
        return "HOLD"
    if quadrant == "RISK_OFF":
        return "REDUCE_25"
    if state == "CAPITULATION":
        return "REDUCE_50"
    if momentum_signal == "空仓" and state != "REPAIR":
        return "REDUCE_50"
    if momentum_signal == "持仓" and quadrant == "RISK_ON_CONFIRMED" and can_add:
        return "ADD_25"
    return "HOLD"
