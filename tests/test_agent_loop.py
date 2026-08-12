"""The critical integration tests: agentic loop, critique, fallback, regression.

All runs use synthetic data (or monkeypatched data loading) and a scripted
FakeProvider — hermetic, no network, no real LLM.
"""

import json

import pytest

from stock_loop_lab.config import AppConfig
from stock_loop_lab.data import clear_synthetic_fallbacks, synthetic_fallbacks
from stock_loop_lab.loop_engine import LoopEngine, load_state_from_journal
from tests.conftest import FakeProvider, make_small_config

MOMENTUM_BATCH = (
    '{"proposals": [{"strategy": "momentum", '
    '"params": {"lookback_window": 20, "holding_filter": 0.0}}]}'
)
RSI_BATCH = (
    '{"proposals": [{"strategy": "rsi_mean_reversion", '
    '"params": {"window": 14, "oversold": 30, "exit_level": 55}}]}'
)


def _agent_config(**agent_kwargs) -> AppConfig:
    cfg = make_small_config()
    cfg.agent.enabled = True
    cfg.agent.enable_agentic_search = True
    cfg.agent.enable_critique = False
    cfg.agent.seed_sample_size = 2
    cfg.agent.min_history_for_search = 1
    cfg.agent.proposals_per_round = 1
    for k, v in agent_kwargs.items():
        setattr(cfg.agent, k, v)
    return cfg


class TestStaticPathRegression:
    def test_disabled_uses_static_path_and_no_provider(self, tmp_path):
        """agent.enabled=False must behave exactly like the legacy loop."""
        cfg = make_small_config()  # agent.enabled defaults to False
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        assert engine.provider is None  # no LLM resolution, no network probe
        state = engine.run()

        names = [(it.strategy_name, it.parameters) for it in state.iterations]
        # buy_and_hold first, then grid in _expand_strategy_params order
        assert names[0] == ("buy_and_hold", {})
        assert ("sma_crossover", {"fast_window": 10, "slow_window": 100}) in names
        assert ("sma_crossover", {"fast_window": 20, "slow_window": 100}) in names
        assert state.total_iterations == 3


class TestAgenticRun:
    def test_seed_then_proposals_all_tickers_once(self, tmp_path):
        cfg = _agent_config()
        provider = FakeProvider(responses=[MOMENTUM_BATCH, RSI_BATCH])
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.provider = provider
        state = engine.run()

        names = [(it.strategy_name, it.parameters) for it in state.iterations]
        # Seed: buy_and_hold + the first seed_sample_size grid combos
        assert names[:3] == [
            ("buy_and_hold", {}),
            ("sma_crossover", {"fast_window": 10, "slow_window": 100}),
            ("sma_crossover", {"fast_window": 20, "slow_window": 100}),
        ]
        # LLM proposals ran after the seed, one combo per ticker
        assert ("momentum", {"lookback_window": 20, "holding_filter": 0.0}) in names
        assert ("rsi_mean_reversion", {"window": 14, "oversold": 30, "exit_level": 55}) in names
        # No combo ran twice
        assert len(names) == len(set((n, str(p)) for n, p in names))
        assert state.total_iterations == 5
        # Provider was asked for proposals
        assert len(provider.calls) >= 2

    def test_llm_failure_falls_back_to_grid(self, tmp_path):
        cfg = _agent_config(seed_sample_size=1)  # leave one grid combo unseeded
        provider = FakeProvider(fail_always=True)
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.provider = provider
        state = engine.run()

        names = [it.strategy_name for it in state.iterations]
        assert names == ["buy_and_hold", "sma_crossover", "sma_crossover"]
        # The unseeded grid combo was covered by the deterministic fallback
        params = [it.parameters for it in state.iterations]
        assert {"fast_window": 20, "slow_window": 100} in params

    def test_min_history_gate_skips_llm(self, tmp_path):
        cfg = _agent_config(min_history_for_search=1000)
        provider = FakeProvider()
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.provider = provider
        state = engine.run()

        assert state.total_iterations == 3  # seed only; grid exhausted
        assert provider.calls == []  # LLM never consulted

    def test_duplicate_proposal_not_rerun(self, tmp_path):
        """A proposal identical to a seeded combo must be dropped."""
        cfg = _agent_config()
        dup_batch = (
            '{"proposals": [{"strategy": "sma_crossover", '
            '"params": {"fast_window": 10, "slow_window": 100}}]}'
        )
        provider = FakeProvider(responses=[dup_batch])
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.provider = provider
        state = engine.run()

        names = [(it.strategy_name, it.parameters) for it in state.iterations]
        assert names.count(("sma_crossover", {"fast_window": 10, "slow_window": 100})) == 1


class TestCritique:
    def test_accepted_gets_critique_rejected_does_not(self, tmp_path):
        cfg = make_small_config()
        cfg.agent.enabled = True
        cfg.agent.enable_agentic_search = False  # static path, critique only
        cfg.agent.enable_critique = True
        provider = FakeProvider(default="- 风险提示：参数敏感。")
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.provider = provider
        state = engine.run()

        accepted = [it for it in state.iterations if it.accepted]
        others = [it for it in state.iterations if not it.accepted]
        assert accepted  # relaxed gates should accept most synthetic runs
        for it in accepted:
            assert "AI critique:" in it.improvement_notes
        for it in others:
            assert it.improvement_notes == ""
        # The critique must also be persisted to the journal
        lines = (tmp_path / "loop_journal.jsonl").read_text(encoding="utf-8").strip().split("\n")
        notes = [json.loads(l)["improvement_notes"] for l in lines]
        assert any("AI critique:" in n for n in notes)

    def test_new_best_keeps_static_prefix(self, tmp_path):
        cfg = make_small_config()
        cfg.agent.enabled = True
        cfg.agent.enable_agentic_search = False
        cfg.agent.enable_critique = True
        provider = FakeProvider(default="- 风险提示。")
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.provider = provider
        state = engine.run()

        best = state.best_candidate
        assert best is not None
        assert "New best: sharpe=" in best.improvement_notes
        assert "AI critique:" in best.improvement_notes

    def test_critique_failure_keeps_base_notes(self, tmp_path):
        cfg = make_small_config()
        cfg.agent.enabled = True
        cfg.agent.enable_agentic_search = False
        cfg.agent.enable_critique = True
        provider = FakeProvider(fail_always=True)
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.provider = provider
        state = engine.run()

        # LLM errors must never escape the loop; notes degrade to the static stub
        assert all(not it.errors for it in state.iterations)
        for it in state.iterations:
            if it.accepted:
                assert "AI critique:" not in it.improvement_notes


class TestJournalReconstruction:
    def test_roundtrip_restores_metrics_and_best(self, tmp_path):
        cfg = make_small_config()
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.run()

        state = load_state_from_journal(tmp_path / "loop_journal.jsonl")
        assert len(state.iterations) == 3
        assert state.total_iterations == 3
        # Metrics objects were restored (not dropped like the old cmd_report)
        for it in state.iterations:
            assert it.test_metrics is not None
            assert hasattr(it.test_metrics, "sharpe_ratio")
        # Best candidate re-derived from journal sharpe values
        assert state.best_candidate is not None
        assert state.best_candidate.test_metrics.sharpe_ratio == state.best_test_sharpe


class TestRunFixed:
    def test_runs_strategy_on_every_ticker(self, tmp_path):
        cfg = make_small_config()
        cfg.data.tickers = ["SPY", "QQQ"]
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        state = engine.run_fixed("momentum", {"lookback_window": 20, "holding_filter": 0.0})

        assert state.total_iterations == 2
        assert [it.ticker for it in state.iterations] == ["SPY", "QQQ"]
        assert all(it.strategy_name == "momentum" for it in state.iterations)
        assert all(it.parameters == {"lookback_window": 20, "holding_filter": 0.0}
                   for it in state.iterations)


class TestSyntheticFallbackTracking:
    def test_ticker_recorded_on_synthetic_fallback(self, tmp_path, monkeypatch):
        def boom(ticker, *a, **k):
            raise ValueError(f"No data returned for ticker {ticker}")

        monkeypatch.setattr("stock_loop_lab.data.download_ticker", boom)
        clear_synthetic_fallbacks()
        cfg = make_small_config()
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.run()
        assert "SPY" in synthetic_fallbacks

    def test_synthetic_fallback_covers_late_request_window(self, monkeypatch):
        """Regression: a fallback anchored at 2020-01-01 must not slice empty
        for a request window that starts after the series ends."""
        import pandas as pd

        from stock_loop_lab.data import load_ticker_data

        def boom(ticker, *a, **k):
            raise ValueError("nope")

        monkeypatch.setattr("stock_loop_lab.data.download_ticker", boom)
        df = load_ticker_data("SPY", "2025-01-01", "2025-06-01")
        assert len(df) > 0
        assert df.index.min() >= pd.Timestamp("2025-01-01")
        assert df.index.max() <= pd.Timestamp("2025-06-01")

    def test_cleared_between_runs(self, tmp_path, monkeypatch):
        def boom(ticker, *a, **k):
            raise ValueError("nope")

        monkeypatch.setattr("stock_loop_lab.data.download_ticker", boom)
        cfg = make_small_config()
        engine = LoopEngine(cfg, outputs_dir=tmp_path)
        engine.run()
        assert "SPY" in synthetic_fallbacks
        clear_synthetic_fallbacks()
        assert synthetic_fallbacks == set()
