"""Tests for ProposalGenerator, NL strategy generation, and history formatting."""

import pytest

from stock_loop_lab.agent.history import format_history
from stock_loop_lab.agent.search import NLStrategyError, ProposalGenerator, generate_strategy_from_nl
from stock_loop_lab.config import AppConfig
from stock_loop_lab.loop_engine import LoopIteration, LoopState
from stock_loop_lab.metrics import Metrics
from tests.conftest import FakeProvider

GRID = [
    ("sma_crossover", {"fast_window": 10, "slow_window": 100}),
    ("sma_crossover", {"fast_window": 20, "slow_window": 100}),
]

VALID_BATCH = (
    '{"proposals": ['
    '  {"strategy": "momentum", "params": {"lookback_window": 20, "holding_filter": 0.0}},'
    '  {"strategy": "sma_crossover", "params": {"fast_window": 5, "slow_window": 50}}'
    "]}"
)


def _cfg() -> AppConfig:
    config = AppConfig()
    config.agent.proposals_per_round = 2
    config.agent.max_proposal_retries = 1
    return config


class TestProposalGenerator:
    def test_valid_batch_returned_and_marked(self):
        provider = FakeProvider(responses=[VALID_BATCH])
        gen = ProposalGenerator(provider, _cfg(), GRID)
        out = gen.propose("history...")
        assert len(out) == 2
        assert ("momentum", {"lookback_window": 20, "holding_filter": 0.0}) in out
        # Second proposal attempt with the same batch must reject as duplicates
        provider.responses = [VALID_BATCH]
        out2 = gen.propose("history...")
        assert out2 == []

    def test_invalid_then_valid_retries_with_error(self):
        provider = FakeProvider(responses=["这不是 JSON", VALID_BATCH])
        gen = ProposalGenerator(provider, _cfg(), GRID)
        out = gen.propose("history...")
        assert len(out) == 2
        assert len(provider.calls) == 2
        assert "错误" in provider.calls[1][1]

    def test_fail_always_returns_empty(self):
        provider = FakeProvider(fail_always=True)
        gen = ProposalGenerator(provider, _cfg(), GRID)
        assert gen.propose("history...") == []
        # 2 validation attempts x 2 complete_with_retry calls each = 4
        assert len(provider.calls) == 4

    def test_duplicates_only_returns_empty(self):
        provider = FakeProvider(
            responses=[
                '{"proposals": [{"strategy": "sma_crossover", '
                '"params": {"fast_window": 10, "slow_window": 100}}]}'
            ]
        )
        gen = ProposalGenerator(provider, _cfg(), GRID)
        gen.mark_used("sma_crossover", {"fast_window": 10, "slow_window": 100})
        assert gen.propose("history...") == []

    def test_fallback_grid_items_deterministic_and_skips_used(self):
        provider = FakeProvider()
        gen = ProposalGenerator(provider, _cfg(), GRID)
        gen.mark_used("sma_crossover", {"fast_window": 10, "slow_window": 100})
        assert gen.fallback_grid_items(1) == [
            ("sma_crossover", {"fast_window": 20, "slow_window": 100})
        ]
        assert gen.fallback_grid_items(5) == []  # grid exhausted

    def test_hard_cap_at_k(self):
        provider = FakeProvider(
            responses=[
                '{"proposals": ['
                '{"strategy": "momentum", "params": {"lookback_window": 20, "holding_filter": 0.0}},'
                '{"strategy": "momentum", "params": {"lookback_window": 30, "holding_filter": 0.0}},'
                '{"strategy": "momentum", "params": {"lookback_window": 40, "holding_filter": 0.0}}'
                "]}"
            ]
        )
        cfg = _cfg()
        cfg.agent.proposals_per_round = 2
        gen = ProposalGenerator(provider, cfg, GRID)
        out = gen.propose("history...")
        assert len(out) == 2


class TestGenerateStrategyFromNL:
    def test_happy_path(self):
        provider = FakeProvider(
            responses=[
                '{"strategy": "rsi_mean_reversion", '
                '"params": {"window": 14, "oversold": 30, "exit_level": 55}}'
            ]
        )
        name, params = generate_strategy_from_nl(provider, _cfg(), "RSI 超卖买入，超买卖出")
        assert name == "rsi_mean_reversion"
        assert params == {"window": 14, "oversold": 30, "exit_level": 55}

    def test_invalid_then_valid(self):
        provider = FakeProvider(
            responses=[
                "很抱歉，我输出失败了",
                '{"strategy": "momentum", "params": {"lookback_window": 20, "holding_filter": 0.0}}',
            ]
        )
        name, params = generate_strategy_from_nl(provider, _cfg(), "趋势跟踪")
        assert name == "momentum"
        assert len(provider.calls) == 2

    def test_always_invalid_raises(self):
        provider = FakeProvider(responses=["garbage", "more garbage"])
        with pytest.raises(NLStrategyError):
            generate_strategy_from_nl(provider, _cfg(), "whatever")


class TestFormatHistory:
    def _state(self) -> LoopState:
        state = LoopState()
        state.iterations = [
            LoopIteration(
                iteration=1,
                ticker="SPY",
                strategy_name="buy_and_hold",
                accepted=True,
                train_metrics=Metrics(sharpe_ratio=0.5, cagr=0.1),
                test_metrics=Metrics(sharpe_ratio=0.4, cagr=0.08, max_drawdown=-0.1),
            ),
            LoopIteration(
                iteration=2,
                ticker="SPY",
                strategy_name="momentum",
                parameters={"lookback_window": 20, "holding_filter": 0.0},
                accepted=False,
                rejection_reasons=["sharpe=0.1 < min=0.2"],
                test_metrics=Metrics(sharpe_ratio=0.1, cagr=0.01, max_drawdown=-0.2),
            ),
        ]
        return state

    def test_lines_contain_key_info(self):
        text = format_history(self._state(), window=10)
        assert "[1] SPY buy_and_hold" in text
        assert "ACCEPTED" in text
        assert "[2] SPY momentum {'lookback_window': 20, 'holding_filter': 0.0}" in text
        assert "REJECTED(" in text
        assert "test_s=" in text

    def test_window_slices(self):
        state = self._state()
        state.iterations.append(
            LoopIteration(iteration=3, ticker="SPY", strategy_name="momentum")
        )
        text = format_history(state, window=2)
        assert "[1]" not in text  # windowed out
        assert "[2]" in text
        assert "[3]" in text
