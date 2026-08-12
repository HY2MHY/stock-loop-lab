"""Tests for the AI Research Insights report section."""

import pytest

from stock_loop_lab.config import AppConfig
from stock_loop_lab.loop_engine import LoopIteration, LoopState
from stock_loop_lab.metrics import Metrics
from stock_loop_lab.reporting import generate_all_reports, generate_summary_md
from tests.conftest import FakeProvider


def _state() -> LoopState:
    state = LoopState()
    state.total_iterations = 3
    state.iterations = [
        LoopIteration(
            iteration=1,
            ticker="SPY",
            strategy_name="buy_and_hold",
            accepted=True,
            test_metrics=Metrics(
                sharpe_ratio=0.9, cagr=0.1, max_drawdown=-0.05, annualized_volatility=0.15,
            ),
        ),
        LoopIteration(
            iteration=2,
            ticker="SPY",
            strategy_name="momentum",
            parameters={"lookback_window": 20, "holding_filter": 0.0},
            accepted=True,
            test_metrics=Metrics(
                sharpe_ratio=1.2, cagr=0.12, max_drawdown=-0.06, annualized_volatility=0.14,
            ),
        ),
        LoopIteration(
            iteration=3,
            ticker="SPY",
            strategy_name="sma_crossover",
            parameters={"fast_window": 10, "slow_window": 100},
            accepted=False,
            rejection_reasons=["sharpe=0.1 < min=0.2"],
            test_metrics=Metrics(sharpe_ratio=0.1, cagr=0.01, max_drawdown=-0.2),
        ),
    ]
    state.best_candidate = state.iterations[1]
    state.best_test_sharpe = 1.2
    return state


class TestAiInsightsSection:
    def _write(self, tmp_path, name, **kwargs):
        path = generate_summary_md(_state(), kwargs.pop("config"), tmp_path / name, **kwargs)
        return (tmp_path / name).read_text(encoding="utf-8")

    def test_absent_without_provider(self, tmp_path):
        cfg = AppConfig()
        cfg.agent.enabled = True
        cfg.agent.enable_report = True
        content = self._write(tmp_path, "s.md", config=cfg, provider=None)
        assert "## AI Research Insights" not in content

    def test_absent_when_feature_off(self, tmp_path):
        cfg = AppConfig()  # agent.enabled defaults False
        provider = FakeProvider(default="- 洞察")
        content = self._write(tmp_path, "s.md", config=cfg, provider=provider)
        assert "## AI Research Insights" not in content

    def test_present_before_limitations(self, tmp_path):
        cfg = AppConfig()
        cfg.agent.enabled = True
        cfg.agent.enable_report = True
        provider = FakeProvider(default="- 洞察一\n- 洞察二")
        content = self._write(tmp_path, "s.md", config=cfg, provider=provider)
        assert "## AI Research Insights" in content
        assert "- 洞察一" in content
        assert content.index("## AI Research Insights") < content.index("## Limitations")

    def test_llm_failure_omits_section(self, tmp_path):
        cfg = AppConfig()
        cfg.agent.enabled = True
        cfg.agent.enable_report = True
        provider = FakeProvider(fail_always=True)
        content = self._write(tmp_path, "s.md", config=cfg, provider=provider)
        assert "## AI Research Insights" not in content

    def test_generate_all_reports_passes_provider(self, tmp_path):
        cfg = AppConfig()
        cfg.agent.enabled = True
        cfg.agent.enable_report = True
        cfg.loop.top_n_reports = 3
        provider = FakeProvider(default="- 洞察")
        paths = generate_all_reports(_state(), cfg, tmp_path, provider=provider)
        content = (tmp_path / "summary.md").read_text(encoding="utf-8")
        assert "## AI Research Insights" in content
        assert paths["summary"].endswith("summary.md")

    def test_none_provider_output_identical_to_static(self, tmp_path):
        """With a NoneProvider the report must be byte-identical to no provider."""
        from stock_loop_lab.agent.provider import NoneProvider

        cfg = AppConfig()
        cfg.agent.enabled = True
        cfg.agent.enable_report = True
        none_provider = NoneProvider()
        content_none = self._write(tmp_path, "a.md", config=cfg, provider=none_provider)
        content_absent = self._write(tmp_path, "b.md", config=cfg, provider=None)
        assert content_none == content_absent
