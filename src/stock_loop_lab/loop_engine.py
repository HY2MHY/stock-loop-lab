"""Loop Engine: PLAN → RUN → VALIDATE → CRITIQUE → ADJUST → REPORT.

Runs a controlled research loop over strategies, parameters, and tickers,
recording every iteration.

Two paths:
- ``_run_static`` — the original deterministic grid search (default, verbatim).
- ``_run_agentic`` — LLM-driven parameter search: the model proposes candidate
  (strategy, params) combos from the journal history; the grid is the fallback
  whenever the LLM is unavailable, invalid, or repetitive.
"""

from __future__ import annotations

import copy
import json
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from stock_loop_lab.backtest import BacktestResult, run_backtest
from stock_loop_lab.config import AppConfig
from stock_loop_lab.data import clear_synthetic_fallbacks, load_ticker_data
from stock_loop_lab.metrics import Metrics, compute_metrics, metrics_to_dict
from stock_loop_lab.strategies import StrategyResult, get_strategy
from stock_loop_lab.utils import log_loop_iteration, now_iso

# Agent package imports are safe here: agent.* never imports loop_engine at
# runtime (history.py uses duck typing to avoid the cycle).
from stock_loop_lab.agent.history import format_history
from stock_loop_lab.agent.provider import LLMError, get_provider
from stock_loop_lab.agent.search import ProposalGenerator


@dataclass
class LoopIteration:
    """Record of one loop iteration."""

    iteration: int
    ticker: str
    strategy_name: str
    parameters: dict = field(default_factory=dict)
    data_range: str = ""
    train_metrics: Optional[Metrics] = None
    test_metrics: Optional[Metrics] = None
    accepted: bool = False
    rejection_reasons: list[str] = field(default_factory=list)
    improvement_notes: str = ""
    errors: list[str] = field(default_factory=list)
    timestamp: str = ""


@dataclass
class LoopState:
    """Mutable state for the loop engine."""

    iterations: list[LoopIteration] = field(default_factory=list)
    best_candidate: Optional[LoopIteration] = None
    best_test_sharpe: float = -999.0
    no_improvement_count: int = 0
    total_iterations: int = 0


def _expand_strategy_params(config: AppConfig) -> list[tuple[str, dict]]:
    """Expand the config into a flat list of (strategy_name, params) tuples."""
    work: list[tuple[str, dict]] = []
    sc = config.strategies

    # SMA crossover
    if sc.sma_crossover.enabled:
        for fast in sc.sma_crossover.fast_windows:
            for slow in sc.sma_crossover.slow_windows:
                if fast < slow:
                    work.append(("sma_crossover", {"fast_window": fast, "slow_window": slow}))

    # RSI mean reversion
    if sc.rsi_mean_reversion.enabled:
        for w in sc.rsi_mean_reversion.windows:
            for os_val in sc.rsi_mean_reversion.oversold_levels:
                for ex in sc.rsi_mean_reversion.exit_levels:
                    if ex > os_val:
                        work.append(
                            ("rsi_mean_reversion", {"window": w, "oversold": os_val, "exit_level": ex})
                        )

    # RSI mean reversion + SMA trend-stop
    if sc.rsi_sma_stop.enabled:
        for w in sc.rsi_sma_stop.windows:
            for os_val in sc.rsi_sma_stop.oversold_levels:
                for ex in sc.rsi_sma_stop.exit_levels:
                    for sw in sc.rsi_sma_stop.sma_stop_windows:
                        if ex > os_val:
                            work.append(
                                (
                                    "rsi_sma_stop",
                                    {
                                        "window": w,
                                        "oversold": os_val,
                                        "exit_level": ex,
                                        "sma_stop_window": sw,
                                    },
                                )
                            )

    # Momentum
    if sc.momentum.enabled:
        for lw in sc.momentum.lookback_windows:
            for hf in sc.momentum.holding_filters:
                work.append(("momentum", {"lookback_window": lw, "holding_filter": hf}))

    # Momentum + volume confirmation
    if sc.momentum_volume.enabled:
        for lw in sc.momentum_volume.lookback_windows:
            for hf in sc.momentum_volume.holding_filters:
                for vr in sc.momentum_volume.volume_ratios:
                    work.append(
                        (
                            "momentum_volume",
                            {"lookback_window": lw, "holding_filter": hf, "volume_ratio": vr},
                        )
                    )

    # EMA stack (multi-layer trend filter)
    if sc.ema_stack.enabled:
        for f in sc.ema_stack.fast_windows:
            for m in sc.ema_stack.mid_windows:
                for s in sc.ema_stack.slow_windows:
                    for lg in sc.ema_stack.long_windows:
                        if f < m < s < lg:
                            work.append(
                                (
                                    "ema_stack",
                                    {
                                        "fast_window": f,
                                        "mid_window": m,
                                        "slow_window": s,
                                        "long_window": lg,
                                    },
                                )
                            )

    # EMA/MA golden cross
    if sc.ema_crossover.enabled:
        for f in sc.ema_crossover.fast_windows:
            for s in sc.ema_crossover.slow_windows:
                if f < s:
                    work.append(
                        ("ema_crossover", {"fast_window": f, "slow_window": s})
                    )

    # Volatility filter
    if sc.volatility_filter.enabled:
        for sw in sc.volatility_filter.sma_windows:
            for vw in sc.volatility_filter.volatility_windows:
                for mv in sc.volatility_filter.max_volatility_levels:
                    work.append(
                        (
                            "volatility_filter",
                            {"sma_window": sw, "volatility_window": vw, "max_volatility": mv},
                        )
                    )

    return work


def _train_test_split(df: pd.DataFrame, train_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into train and test periods by date."""
    dates = df.index.sort_values()
    split_idx = int(len(dates) * train_ratio)
    split_date = dates[split_idx]
    train = df.loc[df.index <= split_date].copy()
    test = df.loc[df.index > split_date].copy()
    return train, test


def _validate_metrics(
    m: Metrics,
    config: AppConfig,
) -> list[str]:
    """Check metrics against rejection rules. Returns list of reasons (empty = accepted)."""
    reasons: list[str] = []
    vc = config.validation

    if m.max_drawdown < vc.max_drawdown_limit:
        reasons.append(f"max_drawdown={m.max_drawdown:.4f} < limit={vc.max_drawdown_limit}")

    if m.sharpe_ratio < vc.min_test_sharpe:
        reasons.append(f"sharpe={m.sharpe_ratio:.4f} < min={vc.min_test_sharpe}")

    if vc.require_positive_test_cagr and m.cagr <= 0:
        reasons.append(f"cagr={m.cagr:.4f} <= 0")

    if m.num_trades < vc.min_trades:
        reasons.append(f"num_trades={m.num_trades} < min={vc.min_trades}")

    if m.errors:
        reasons.append(f"metrics_errors={m.errors}")

    return reasons


def _evaluate_train_test(
    df: pd.DataFrame,
    strategy_name: str,
    params: dict,
    config: AppConfig,
    ticker: str,
) -> tuple[Optional[Metrics], Optional[Metrics], list[str]]:
    """Run strategy on train split, validate, then run on test split.

    Returns (train_metrics, test_metrics, rejection_reasons).
    If train fails, test is skipped.
    """
    train, test = _train_test_split(df, config.validation.train_ratio)

    strategy_fn = get_strategy(strategy_name)

    # Train
    train_result: StrategyResult = strategy_fn(train, **params)
    if train_result.signals is None or len(train_result.signals) < 2:
        return None, None, ["Insufficient train data for signals"]

    bt_train = run_backtest(
        train,
        train_result,
        initial_capital=config.backtest.initial_capital,
        transaction_cost_bps=config.backtest.transaction_cost_bps,
        slippage_bps=config.backtest.slippage_bps,
        ticker=ticker,
    )

    if bt_train.equity_curve is None:
        return None, None, ["Backtest produced no equity curve for train"]

    train_metrics = compute_metrics(
        bt_train.equity_curve,
        bt_train.positions,
        bt_train.trades,
        risk_free_rate=config.backtest.risk_free_rate,
    )

    # Test
    test_result: StrategyResult = strategy_fn(test, **params)
    if test_result.signals is None or len(test_result.signals) < 2:
        return train_metrics, None, ["Insufficient test data for signals"]

    bt_test = run_backtest(
        test,
        test_result,
        initial_capital=config.backtest.initial_capital,
        transaction_cost_bps=config.backtest.transaction_cost_bps,
        slippage_bps=config.backtest.slippage_bps,
        ticker=ticker,
    )

    if bt_test.equity_curve is None:
        return train_metrics, None, ["Backtest produced no equity curve for test"]

    test_metrics = compute_metrics(
        bt_test.equity_curve,
        bt_test.positions,
        bt_test.trades,
        risk_free_rate=config.backtest.risk_free_rate,
    )

    # Validate test metrics
    rejection_reasons = _validate_metrics(test_metrics, config)

    # Extra check: train works but test fails
    if (
        train_metrics.sharpe_ratio > 0.3
        and test_metrics.sharpe_ratio < 0
        and "train-only-overfit" not in [r.split(":")[0] for r in rejection_reasons]
    ):
        rejection_reasons.append(
            f"train_only_overfit: train_sharpe={train_metrics.sharpe_ratio:.4f}, "
            f"test_sharpe={test_metrics.sharpe_ratio:.4f}"
        )

    return train_metrics, test_metrics, rejection_reasons


class LoopEngine:
    """Controlled research loop: PLAN → RUN → VALIDATE → CRITIQUE → ADJUST → REPORT."""

    def __init__(self, config: AppConfig, outputs_dir: str | Path = "outputs"):
        self.config = config
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.state = LoopState()
        self.journal_path = self.outputs_dir / "loop_journal.jsonl"
        # Resolve the LLM provider only when agent features are enabled, so the
        # default deterministic path never probes the network.
        self.provider = get_provider(config.llm) if config.agent.enabled else None

    def run(self) -> LoopState:
        """Execute the full loop engineering pipeline."""
        clear_synthetic_fallbacks()
        if self.config.agent.enabled and self.config.agent.enable_agentic_search:
            return self._run_agentic()
        return self._run_static()

    def _run_static(self) -> LoopState:
        """The original deterministic grid-search loop (behavior unchanged)."""
        cfg = self.config

        # ---- PLAN ----
        work_items = _expand_strategy_params(cfg)
        tickers = cfg.data.tickers

        # Build interleaved work list so every ticker gets tested
        # before patience can expire on one ticker alone.
        full_work: list[tuple[str, str, dict]] = []
        for ticker in tickers:
            full_work.append((ticker, "buy_and_hold", {}))
        # Round-robin: ticker 0 strategy 0, ticker 1 strategy 0, ..., ticker 0 strategy 1, ...
        max_strategies = len(work_items)
        for si in range(max_strategies):
            sname, sparams = work_items[si]
            for ticker in tickers:
                full_work.append((ticker, sname, sparams))

        max_iter = min(cfg.loop.max_iterations, len(full_work))
        patience = cfg.loop.patience
        # Reset patience when switching tickers so later tickers get a fair run
        prev_ticker: str | None = None

        # ---- RUN ----
        for i in range(max_iter):
            ticker, sname, sparams = full_work[i]
            if prev_ticker is not None and ticker != prev_ticker:
                self.state.no_improvement_count = 0
            prev_ticker = ticker
            self._execute_iteration(ticker, sname, sparams, i + 1)

            # ---- ADJUST ----
            if self.state.no_improvement_count >= patience:
                break

        # ---- REPORT ----
        return self.state

    def _run_agentic(self) -> LoopState:
        """LLM-driven loop: seed the grid, then the agent proposes candidates.

        Every global (strategy, params) combo — from seed, LLM, or grid
        fallback — is expanded round-robin across ALL tickers, so no ticker can
        be starved and the patience reset on ticker switch keeps its meaning.
        """
        cfg = self.config
        tickers = cfg.data.tickers
        grid = _expand_strategy_params(cfg)  # unchanged fallback path
        ac = cfg.agent
        max_iter = cfg.loop.max_iterations
        patience = cfg.loop.patience
        generator = ProposalGenerator(self.provider, cfg, grid)

        queue: deque[tuple[str, str, dict]] = deque()
        seen: set[tuple[str, str, tuple]] = set()

        def _enqueue(sname: str, sparams: dict) -> None:
            """Round-robin expansion: each global combo runs on EVERY ticker, once."""
            for t in tickers:
                key = (t, sname, _params_key(sparams))
                if key not in seen:
                    queue.append((t, sname, copy.deepcopy(sparams)))
                    seen.add(key)

        # ---- PLAN: seed queue ----
        for t in tickers:
            _enqueue("buy_and_hold", {})  # benchmark first, as today
        for sname, sparams in grid[: ac.seed_sample_size]:
            generator.mark_used(sname, sparams)
            _enqueue(sname, sparams)

        # ---- RUN ----
        prev_ticker: str | None = None
        i = 0
        while i < max_iter and queue:
            ticker, sname, sparams = queue.popleft()
            if prev_ticker is not None and ticker != prev_ticker:
                self.state.no_improvement_count = 0
            prev_ticker = ticker
            self._execute_iteration(ticker, sname, sparams, i + 1)
            i += 1

            # ---- ADJUST: agentic proposal round when the queue runs dry ----
            if not queue and i < max_iter:
                if len(self.state.iterations) >= ac.min_history_for_search:
                    history = format_history(self.state, ac.history_window)
                    try:
                        for sname, sparams in generator.propose(history):
                            _enqueue(sname, sparams)
                    except LLMError:
                        pass  # propose() already swallows; belt & suspenders
                # Deterministic grid fallback top-up (covers LLM failure AND
                # seed exhaustion; keeps the run going when the LLM is useless).
                while len(queue) < ac.proposals_per_round * len(tickers):
                    items = generator.fallback_grid_items(1)
                    if not items:
                        break
                    _enqueue(*items[0])

            # ---- ADJUST (patience) ----
            if self.state.no_improvement_count >= patience:
                break

        return self.state

    def run_fixed(self, strategy_name: str, params: dict) -> LoopState:
        """Run one (strategy, params) on every configured ticker; journaled."""
        clear_synthetic_fallbacks()
        prev_ticker: str | None = None
        for i, ticker in enumerate(self.config.data.tickers, 1):
            if prev_ticker is not None and ticker != prev_ticker:
                self.state.no_improvement_count = 0
            prev_ticker = ticker
            self._execute_iteration(ticker, strategy_name, params, i)
        return self.state

    def _execute_iteration(
        self, ticker: str, sname: str, sparams: dict, number: int
    ) -> LoopIteration:
        """Run one iteration: data → train/test → validate → journal.

        Shared by the static, agentic, and fixed-strategy paths.
        """
        iteration = LoopIteration(
            iteration=number,
            ticker=ticker,
            strategy_name=sname,
            parameters=copy.deepcopy(sparams),
            timestamp=now_iso(),
        )

        try:
            df = load_ticker_data(
                ticker,
                self.config.data.start_date,
                self.config.data.end_date,
                self.config.data.interval,
                csv_dir=self.config.data.csv_dir if self.config.data.csv_dir else None,
                allow_synthetic_fallback=True,
            )
            iteration.data_range = f"{df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}"

            # ---- VALIDATE ----
            train_m, test_m, rejections = _evaluate_train_test(
                df, sname, sparams, self.config, ticker
            )
            iteration.train_metrics = train_m
            iteration.test_metrics = test_m

            if test_m is not None and not rejections:
                iteration.accepted = True

                # Check if best so far
                is_best = test_m.sharpe_ratio > self.state.best_test_sharpe
                if is_best:
                    self.state.best_test_sharpe = test_m.sharpe_ratio
                    self.state.best_candidate = iteration
                    self.state.no_improvement_count = 0
                else:
                    self.state.no_improvement_count += 1

                # ---- CRITIQUE ----
                iteration.improvement_notes = self._notes_for(iteration, is_best)
            else:
                iteration.rejection_reasons = rejections
                self.state.no_improvement_count += 1

        except Exception as e:
            iteration.errors.append(f"{type(e).__name__}: {e}")
            iteration.errors.append(traceback.format_exc(limit=3))
            self.state.no_improvement_count += 1

        self.state.iterations.append(iteration)
        self.state.total_iterations = number

        # Log to journal
        log_loop_iteration(self.journal_path, _iteration_to_record(iteration))
        return iteration

    def _notes_for(self, iteration: LoopIteration, is_best: bool) -> str:
        """Build improvement_notes: the static "New best" stub plus (optionally)
        an AI critique for accepted iterations. Never raises out of the loop."""
        em = iteration.test_metrics
        base = (
            f"New best: sharpe={em.sharpe_ratio:.4f}, "
            f"cagr={em.cagr:.4f}, drawdown={em.max_drawdown:.4f}"
        ) if is_best else ""
        if not (self.config.agent.enabled and self.config.agent.enable_critique):
            return base

        from stock_loop_lab.agent.prompts import critique_prompts
        from stock_loop_lab.agent.provider import complete_with_retry

        sys_p, usr_p = critique_prompts(
            f"Ticker: {iteration.ticker}\nStrategy: {iteration.strategy_name}\n"
            f"Params: {iteration.parameters}\n"
            f"Train: sharpe={iteration.train_metrics.sharpe_ratio:.3f} "
            f"cagr={iteration.train_metrics.cagr:.3f}\n"
            f"Test: sharpe={em.sharpe_ratio:.3f} cagr={em.cagr:.3f} "
            f"dd={em.max_drawdown:.3f} trades={em.num_trades}\nAccepted: True"
        )
        try:
            text = complete_with_retry(self.provider, sys_p, usr_p).strip()
            return f"{base}\nAI critique: {text}" if base else f"AI critique: {text}"
        except LLMError:
            return base  # budget-safe fallback (never raises out of loop)


def _iteration_to_record(iteration: LoopIteration) -> dict:
    """Serialize a LoopIteration to a flat dict for JSONL."""
    rec = {
        "iteration": iteration.iteration,
        "ticker": iteration.ticker,
        "strategy_name": iteration.strategy_name,
        "parameters": iteration.parameters,
        "data_range": iteration.data_range,
        "accepted": iteration.accepted,
        "rejection_reasons": iteration.rejection_reasons,
        "improvement_notes": iteration.improvement_notes,
        "errors": iteration.errors,
        "timestamp": iteration.timestamp,
    }
    if iteration.train_metrics:
        rec["train_metrics"] = metrics_to_dict(iteration.train_metrics)
    if iteration.test_metrics:
        rec["test_metrics"] = metrics_to_dict(iteration.test_metrics)
    return rec


def _params_key(params: dict) -> tuple:
    """Canonical key so 10 / 10.0 / "10" collapse to one param combination."""
    return tuple(
        sorted(
            (k, float(v) if isinstance(v, (int, float)) else str(v))
            for k, v in params.items()
        )
    )


def load_state_from_journal(journal_path: str | Path) -> LoopState:
    """Reconstruct a LoopState from a JSONL journal.

    Restores Metrics objects from the stored dicts (metrics_to_dict keys are
    exactly Metrics field names) and re-derives best_candidate / best_test_sharpe.
    Tolerates pre-existing journals that lack metrics or notes keys.
    """
    state = LoopState()
    with open(journal_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tm = Metrics(**rec["train_metrics"]) if rec.get("train_metrics") else None
            em = Metrics(**rec["test_metrics"]) if rec.get("test_metrics") else None
            it = LoopIteration(
                iteration=rec.get("iteration", 0),
                ticker=rec.get("ticker", ""),
                strategy_name=rec.get("strategy_name", ""),
                parameters=rec.get("parameters", {}),
                data_range=rec.get("data_range", ""),
                train_metrics=tm,
                test_metrics=em,
                accepted=rec.get("accepted", False),
                rejection_reasons=rec.get("rejection_reasons", []),
                improvement_notes=rec.get("improvement_notes", ""),
                errors=rec.get("errors", []),
                timestamp=rec.get("timestamp", ""),
            )
            state.iterations.append(it)
            if it.accepted and em and em.sharpe_ratio > state.best_test_sharpe:
                state.best_test_sharpe = em.sharpe_ratio
                state.best_candidate = it
    state.total_iterations = max((it.iteration for it in state.iterations), default=0)
    return state
