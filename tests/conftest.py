"""Shared fixtures for stock-loop-lab tests.

FakeProvider is the hermetic LLM stand-in used by every agent test: it plays
back scripted responses (or a default), records its calls, and can be told to
fail — no network is ever touched.
"""

from __future__ import annotations

import pytest

from stock_loop_lab.agent.provider import LLMProvider, LLMResponseError
from stock_loop_lab.config import AppConfig


class FakeProvider(LLMProvider):
    """Scripted LLM provider for hermetic tests."""

    name = "fake"

    def __init__(self, responses=None, default=None, fail_always=False):
        self.responses = list(responses or [])
        self.default = default
        self.calls: list[tuple[str, str]] = []
        self.fail_always = fail_always

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.fail_always:
            raise LLMResponseError("scripted failure")
        if self.responses:
            return self.responses.pop(0)
        if self.default is not None:
            return self.default
        raise LLMResponseError("no scripted response")


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


def make_small_config() -> AppConfig:
    """A deterministic, fast agent-mode config (synthetic data, one ticker)."""
    config = AppConfig()
    config.data.tickers = ["SPY"]
    config.loop.max_iterations = 100
    config.loop.patience = 100
    config.loop.top_n_reports = 3
    # Relax validation so most synthetic-data iterations are accepted
    config.validation.min_test_sharpe = -999.0
    config.validation.max_drawdown_limit = -0.99
    config.validation.min_trades = 0
    config.validation.require_positive_test_cagr = False
    # Grid: only two sma combos, so the fallback is finite and predictable
    config.strategies.sma_crossover.fast_windows = [10, 20]
    config.strategies.sma_crossover.slow_windows = [100]
    config.strategies.rsi_mean_reversion.enabled = False
    config.strategies.momentum.enabled = False
    config.strategies.volatility_filter.enabled = False
    return config
