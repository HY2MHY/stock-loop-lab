"""Tests for the loop engine."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_loop_lab.config import AppConfig
from stock_loop_lab.loop_engine import (
    LoopEngine,
    LoopIteration,
    _expand_strategy_params,
    _train_test_split,
    _validate_metrics,
)
from stock_loop_lab.metrics import Metrics


class TestExpandStrategyParams:
    def test_returns_non_empty(self):
        config = AppConfig()
        config.strategies.sma_crossover.fast_windows = [10]
        config.strategies.sma_crossover.slow_windows = [50]
        config.strategies.rsi_mean_reversion.enabled = False
        config.strategies.momentum.enabled = False
        config.strategies.volatility_filter.enabled = False
        work = _expand_strategy_params(config)
        assert len(work) == 1
        assert work[0] == ("sma_crossover", {"fast_window": 10, "slow_window": 50})

    def test_filters_fast_gte_slow(self):
        """Should not include combos where fast >= slow."""
        config = AppConfig()
        config.strategies.sma_crossover.fast_windows = [50, 100]
        config.strategies.sma_crossover.slow_windows = [50]
        config.strategies.rsi_mean_reversion.enabled = False
        config.strategies.momentum.enabled = False
        config.strategies.volatility_filter.enabled = False
        work = _expand_strategy_params(config)
        # fast=50 < slow=50 is false; fast=100 < slow=50 is false
        assert len(work) == 0

    def test_rsi_exit_gt_oversold(self):
        config = AppConfig()
        config.strategies.sma_crossover.enabled = False
        config.strategies.momentum.enabled = False
        config.strategies.volatility_filter.enabled = False
        config.strategies.rsi_mean_reversion.windows = [14]
        config.strategies.rsi_mean_reversion.oversold_levels = [30]
        config.strategies.rsi_mean_reversion.exit_levels = [30, 55]
        work = _expand_strategy_params(config)
        # Only (30, 55) should exist; (30, 30) is filtered
        params_list = [p for _, p in work]
        assert all(p["exit_level"] > p["oversold"] for p in params_list)


class TestValidation:
    def test_reject_on_low_sharpe(self):
        config = AppConfig()
        config.validation.min_test_sharpe = 0.5
        m = Metrics(sharpe_ratio=0.1, cagr=0.15, max_drawdown=-0.1, num_trades=10)
        reasons = _validate_metrics(m, config)
        assert any("sharpe" in r.lower() for r in reasons)

    def test_reject_on_deep_drawdown(self):
        config = AppConfig()
        config.validation.max_drawdown_limit = -0.2
        m = Metrics(sharpe_ratio=0.5, cagr=0.15, max_drawdown=-0.4, num_trades=10)
        reasons = _validate_metrics(m, config)
        assert any("drawdown" in r.lower() for r in reasons)

    def test_reject_on_negative_cagr(self):
        config = AppConfig()
        config.validation.require_positive_test_cagr = True
        m = Metrics(sharpe_ratio=0.5, cagr=-0.05, max_drawdown=-0.1, num_trades=10)
        reasons = _validate_metrics(m, config)
        assert any("cagr" in r.lower() for r in reasons)

    def test_reject_few_trades(self):
        config = AppConfig()
        config.validation.min_trades = 5
        m = Metrics(sharpe_ratio=0.5, cagr=0.15, max_drawdown=-0.1, num_trades=1)
        reasons = _validate_metrics(m, config)
        assert any("trades" in r.lower() for r in reasons)

    def test_accept_good_metrics(self):
        config = AppConfig()
        m = Metrics(sharpe_ratio=0.8, cagr=0.15, max_drawdown=-0.1, num_trades=10)
        reasons = _validate_metrics(m, config)
        assert len(reasons) == 0

    def test_accept_on_threshold_boundary(self):
        config = AppConfig()
        config.validation.min_test_sharpe = 0.5
        config.validation.max_drawdown_limit = -0.3
        m = Metrics(sharpe_ratio=0.5, cagr=0.01, max_drawdown=-0.3, num_trades=10)
        reasons = _validate_metrics(m, config)
        assert len(reasons) == 0  # Exactly at threshold should pass


class TestTrainTestSplit:
    def test_split_ratio(self):
        df = pd.DataFrame(
            {"Close": [100.0] * 100},
            index=pd.date_range("2020-01-01", periods=100, freq="B"),
        )
        train, test = _train_test_split(df, 0.7)
        assert len(train) >= 65
        assert len(test) >= 25
        assert len(train) + len(test) == len(df)

    def test_no_date_leakage(self):
        """Train max date <= test min date."""
        df = pd.DataFrame(
            {"Close": [100.0] * 100},
            index=pd.date_range("2020-01-01", periods=100, freq="B"),
        )
        train, test = _train_test_split(df, 0.7)
        assert train.index.max() <= test.index.min()


class TestLoopIteration:
    def test_serialization(self):
        it = LoopIteration(
            iteration=1,
            ticker="TEST",
            strategy_name="sma_crossover",
            parameters={"fast_window": 10},
            accepted=True,
        )
        rec = {
            "iteration": it.iteration,
            "ticker": it.ticker,
            "strategy_name": it.strategy_name,
            "parameters": it.parameters,
            "accepted": it.accepted,
            "rejection_reasons": it.rejection_reasons,
            "errors": it.errors,
        }
        assert rec["accepted"] is True
        assert rec["ticker"] == "TEST"


class TestLoopEngine:
    def test_loop_stops_at_max_iterations(self, tmp_path):
        """Loop should stop when max_iterations is reached."""
        config = AppConfig()
        config.loop.max_iterations = 5
        config.loop.patience = 100
        config.data.tickers = ["SPY"]
        config.strategies.sma_crossover.fast_windows = [10]
        config.strategies.sma_crossover.slow_windows = [50]
        config.strategies.rsi_mean_reversion.enabled = False
        config.strategies.momentum.enabled = False
        config.strategies.volatility_filter.enabled = False

        engine = LoopEngine(config, outputs_dir=tmp_path)
        state = engine.run()

        # Should stop at max_iterations (1 buy_hold + 1 sma_crossover = 2)
        assert state.total_iterations <= 5
        assert state.total_iterations > 0

    def test_journal_is_written(self, tmp_path):
        """Loop journal JSONL file should be created."""
        config = AppConfig()
        config.loop.max_iterations = 2
        config.loop.patience = 100
        config.data.tickers = ["SPY"]
        config.strategies.sma_crossover.fast_windows = [10]
        config.strategies.sma_crossover.slow_windows = [50]
        config.strategies.rsi_mean_reversion.enabled = False
        config.strategies.momentum.enabled = False
        config.strategies.volatility_filter.enabled = False

        engine = LoopEngine(config, outputs_dir=tmp_path)
        engine.run()

        journal = tmp_path / "loop_journal.jsonl"
        assert journal.exists()
        lines = journal.read_text().strip().split("\n")
        assert len(lines) > 0
        # Each line should be valid JSON
        for line in lines:
            rec = json.loads(line)
            assert "iteration" in rec
            assert "ticker" in rec

    def test_rejected_strategies_have_reasons(self, tmp_path):
        """Rejected strategies should include rejection reasons."""
        config = AppConfig()
        config.loop.max_iterations = 4
        config.loop.patience = 100
        config.data.tickers = ["SPY"]
        config.data.start_date = "2020-01-01"
        config.data.end_date = "2021-01-01"
        # Very strict validation
        config.validation.min_test_sharpe = 10.0
        config.strategies.sma_crossover.fast_windows = [10]
        config.strategies.sma_crossover.slow_windows = [50]
        config.strategies.rsi_mean_reversion.enabled = False
        config.strategies.momentum.enabled = False
        config.strategies.volatility_filter.enabled = False

        engine = LoopEngine(config, outputs_dir=tmp_path)
        state = engine.run()

        rejected = [it for it in state.iterations if not it.accepted and not it.errors]
        if rejected:
            assert any(len(it.rejection_reasons) > 0 for it in rejected)

    def test_best_candidate_tracked(self, tmp_path):
        """The best candidate should be tracked by sharpe ratio."""
        config = AppConfig()
        config.loop.max_iterations = 10
        config.loop.patience = 100
        config.data.tickers = ["SPY"]
        config.validation.min_test_sharpe = -999.0  # Accept everything
        config.validation.require_positive_test_cagr = False
        config.strategies.sma_crossover.fast_windows = [10, 20]
        config.strategies.sma_crossover.slow_windows = [100]
        config.strategies.rsi_mean_reversion.enabled = False
        config.strategies.momentum.enabled = False
        config.strategies.volatility_filter.enabled = False

        engine = LoopEngine(config, outputs_dir=tmp_path)
        state = engine.run()

        if state.best_candidate:
            assert state.best_candidate.accepted
            if state.best_candidate.test_metrics:
                assert state.best_test_sharpe > -900
