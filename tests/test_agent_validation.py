"""Tests for tolerant JSON parsing and LLM proposal validation."""

import pytest

from stock_loop_lab.agent.parsing import JSONParseError, parse_json_response
from stock_loop_lab.agent.validation import (
    normalize_proposal,
    normalize_strategy_name,
)


class TestParseJSONResponse:
    def test_plain_object(self):
        assert parse_json_response('{"a": 1}') == {"a": 1}

    def test_code_fence_json(self):
        text = '```json\n{"strategy": "momentum", "params": {}}\n```'
        assert parse_json_response(text)["strategy"] == "momentum"

    def test_code_fence_no_lang(self):
        text = '```\n{"proposals": []}\n```'
        assert parse_json_response(text) == {"proposals": []}

    def test_prose_wrapped(self):
        text = '好的，我来解析。结果是：{"strategy": "rsi"}，请查收。'
        assert parse_json_response(text)["strategy"] == "rsi"

    def test_trailing_comma_tolerated(self):
        text = '{"proposals": [{"strategy": "momentum", "params": {}},]}'
        out = parse_json_response(text)
        assert len(out["proposals"]) == 1

    def test_array_form(self):
        assert parse_json_response("[1, 2, 3]") == [1, 2, 3]

    def test_bom_stripped(self):
        assert parse_json_response('﻿{"a": 1}') == {"a": 1}

    def test_garbage_raises(self):
        with pytest.raises(JSONParseError):
            parse_json_response("这不是 JSON，完全没有")

    def test_empty_raises(self):
        with pytest.raises(JSONParseError):
            parse_json_response("   ")


class TestNormalizeStrategyName:
    def test_exact(self):
        assert normalize_strategy_name("sma_crossover") == "sma_crossover"

    def test_alias(self):
        assert normalize_strategy_name("sma crossover") == "sma_crossover"
        assert normalize_strategy_name("mean reversion") == "rsi_mean_reversion"
        assert normalize_strategy_name("vol_filter") == "volatility_filter"

    def test_case_and_punctuation(self):
        assert normalize_strategy_name("SMA-Crossover") == "sma_crossover"

    def test_unknown(self):
        assert normalize_strategy_name("neural_net") is None

    def test_non_string(self):
        assert normalize_strategy_name(42) is None


class TestNormalizeProposal:
    def test_valid_sma(self):
        name, params, errors = normalize_proposal(
            {"strategy": "sma_crossover", "params": {"fast_window": 10, "slow_window": 40}}
        )
        assert name == "sma_crossover"
        assert params == {"fast_window": 10, "slow_window": 40}
        assert errors == []

    def test_fast_gte_slow_rejected(self):
        name, _, errors = normalize_proposal(
            {"strategy": "sma_crossover", "params": {"fast_window": 100, "slow_window": 40}}
        )
        assert name is None
        assert any("fast_window" in e for e in errors)

    def test_unknown_strategy(self):
        name, _, errors = normalize_proposal({"strategy": "deep_learning", "params": {}})
        assert name is None
        assert any("unknown strategy" in e for e in errors)

    def test_out_of_range_rsi_oversold(self):
        name, _, errors = normalize_proposal(
            {"strategy": "rsi_mean_reversion", "params": {"window": 14, "oversold": 60, "exit_level": 55}}
        )
        assert name is None
        assert any("out of range" in e for e in errors)

    def test_missing_param(self):
        name, _, errors = normalize_proposal(
            {"strategy": "momentum", "params": {"lookback_window": 20}}
        )
        assert name is None
        assert any("missing param" in e for e in errors)

    def test_float_for_int_coerced(self):
        name, params, _ = normalize_proposal(
            {"strategy": "sma_crossover", "params": {"fast_window": 10.0, "slow_window": "40"}}
        )
        assert name == "sma_crossover"
        assert params == {"fast_window": 10, "slow_window": 40}
        assert isinstance(params["fast_window"], int)
        assert isinstance(params["slow_window"], int)

    def test_uncoercible_value(self):
        name, _, errors = normalize_proposal(
            {"strategy": "sma_crossover", "params": {"fast_window": "abc", "slow_window": 40}}
        )
        assert name is None
        assert any("not a valid int" in e for e in errors)

    def test_bool_rejected_as_int(self):
        name, _, errors = normalize_proposal(
            {"strategy": "sma_crossover", "params": {"fast_window": True, "slow_window": 40}}
        )
        assert name is None

    def test_extra_unknown_keys_dropped(self):
        """Unknown param keys are dropped so the journal stays deterministic."""
        name, params, errors = normalize_proposal(
            {
                "strategy": "momentum",
                "params": {"lookback_window": 20, "holding_filter": 0.0, "magic": 42},
            }
        )
        assert name == "momentum"
        assert params == {"lookback_window": 20, "holding_filter": 0.0}
        assert errors == []

    def test_buy_and_hold_empty_params(self):
        name, params, errors = normalize_proposal({"strategy": "buy_and_hold", "params": {}})
        assert name == "buy_and_hold"
        assert params == {}
        assert errors == []

    def test_momentum_volume_valid(self):
        name, params, errors = normalize_proposal(
            {"strategy": "momentum_volume", "params": {"lookback_window": 20, "holding_filter": 0.1, "volume_ratio": 1.5}}
        )
        assert name == "momentum_volume"
        assert params == {"lookback_window": 20, "holding_filter": 0.1, "volume_ratio": 1.5}
        assert errors == []

    def test_momentum_volume_zero_ratio_allowed(self):
        """volume_ratio <= 0 means 'no volume gate' — must be accepted."""
        name, params, errors = normalize_proposal(
            {"strategy": "momentum_volume", "params": {"lookback_window": 20, "holding_filter": 0.1, "volume_ratio": 0.0}}
        )
        assert name == "momentum_volume"
        assert errors == []

    def test_momentum_volume_out_of_range_ratio(self):
        name, _, errors = normalize_proposal(
            {"strategy": "momentum_volume", "params": {"lookback_window": 20, "holding_filter": 0.1, "volume_ratio": 9.0}}
        )
        assert name is None
        assert any("out of range" in e for e in errors)

    def test_not_a_dict(self):
        name, _, errors = normalize_proposal([1, 2, 3])
        assert name is None
        assert errors

    def test_params_not_a_dict(self):
        name, _, errors = normalize_proposal({"strategy": "momentum", "params": 42})
        assert name is None
        assert any("params must be" in e for e in errors)
