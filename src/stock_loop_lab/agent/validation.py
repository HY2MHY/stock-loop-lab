"""Validate LLM-proposed strategies against the EXISTING registry families.

No code generation/execution: only strategy names + typed params from
STRATEGY_REGISTRY, constrained by per-family semantics. Unknown parameter keys
are DROPPED (strategies accept **kwargs, so this keeps the journal
deterministic).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from stock_loop_lab.strategies import STRATEGY_REGISTRY


@dataclass(frozen=True)
class ParamSpec:
    type: type  # int or float
    min: float
    max: float


PARAM_SPECS: dict[str, dict[str, ParamSpec]] = {
    "sma_crossover": {
        "fast_window": ParamSpec(int, 2, 250),
        "slow_window": ParamSpec(int, 5, 500),
    },
    "rsi_mean_reversion": {
        "window": ParamSpec(int, 2, 100),
        "oversold": ParamSpec(float, 5.0, 45.0),
        "exit_level": ParamSpec(float, 50.0, 95.0),
    },
    "rsi_sma_stop": {
        "window": ParamSpec(int, 2, 100),
        "oversold": ParamSpec(float, 5.0, 45.0),
        "exit_level": ParamSpec(float, 50.0, 95.0),
        "sma_stop_window": ParamSpec(int, 2, 250),
    },
    "momentum": {
        "lookback_window": ParamSpec(int, 2, 250),
        "holding_filter": ParamSpec(float, -0.5, 0.5),
    },
    "momentum_volume": {
        "lookback_window": ParamSpec(int, 2, 250),
        "holding_filter": ParamSpec(float, -0.5, 0.5),
        "volume_ratio": ParamSpec(float, 0.0, 5.0),  # <=0 disables the volume gate
    },
    "ema_stack": {
        "fast_window": ParamSpec(int, 2, 250),
        "mid_window": ParamSpec(int, 5, 500),
        "slow_window": ParamSpec(int, 10, 1000),
        "long_window": ParamSpec(int, 20, 1500),
    },
    "ema_crossover": {
        "fast_window": ParamSpec(int, 2, 250),
        "slow_window": ParamSpec(int, 5, 1000),
    },
    "volatility_filter": {
        "sma_window": ParamSpec(int, 2, 250),
        "volatility_window": ParamSpec(int, 2, 100),
        "max_volatility": ParamSpec(float, 0.05, 1.0),
    },
}

# Cross-parameter constraints derived from strategy semantics.
CROSS_PARAM_CONSTRAINTS: dict[str, list[Callable[[dict], Optional[str]]]] = {
    "sma_crossover": [
        lambda p: None
        if p["fast_window"] < p["slow_window"]
        else "fast_window must be < slow_window",
    ],
    "ema_crossover": [
        lambda p: None
        if p["fast_window"] < p["slow_window"]
        else "fast_window must be < slow_window",
    ],
    "rsi_mean_reversion": [
        lambda p: None
        if p["exit_level"] > p["oversold"]
        else "exit_level must be > oversold",
    ],
    "rsi_sma_stop": [
        lambda p: None
        if p["exit_level"] > p["oversold"]
        else "exit_level must be > oversold",
    ],
    "ema_stack": [
        lambda p: None
        if p["fast_window"] < p["mid_window"] < p["slow_window"] < p["long_window"]
        else "windows must satisfy fast < mid < slow < long",
    ],
}

STRATEGY_ALIASES: dict[str, str] = {
    "sma": "sma_crossover",
    "sma_crossover": "sma_crossover",
    "sma crossover": "sma_crossover",
    "moving_average_crossover": "sma_crossover",
    "rsi": "rsi_mean_reversion",
    "rsi_mean_reversion": "rsi_mean_reversion",
    "mean_reversion": "rsi_mean_reversion",
    "mean reversion": "rsi_mean_reversion",
    "momentum": "momentum",
    "momentum_strategy": "momentum",
    "time_series_momentum": "momentum",
    "volatility": "volatility_filter",
    "volatility_filter": "volatility_filter",
    "vol_filter": "volatility_filter",
    "buy_and_hold": "buy_and_hold",
}


def _coerce(value: Any, spec: ParamSpec) -> Optional[int | float]:
    """Coerce LLM values (float-for-int, numeric strings) or return None."""
    if isinstance(value, bool):
        return None
    if spec.type is int:
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                f = float(value.strip())
                return int(f) if f.is_integer() else None
            except ValueError:
                return None
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def normalize_strategy_name(raw: Any) -> Optional[str]:
    """Map LLM-supplied names to registry keys (aliases + punctuation-tolerant)."""
    if not isinstance(raw, str):
        return None
    key = raw.lower().strip().replace(" ", "_").replace("-", "_")
    if key in STRATEGY_REGISTRY:
        return key
    return STRATEGY_ALIASES.get(key) or STRATEGY_ALIASES.get(raw.lower().strip())


def normalize_proposal(proposal: Any) -> tuple[Optional[str], dict, list[str]]:
    """Validate one proposal dict -> (strategy_name, clean_params, errors).

    Unknown param keys are dropped. Missing required params or out-of-range
    values produce errors. Returns (None, {}, errors) on failure.
    """
    errors: list[str] = []
    if not isinstance(proposal, dict):
        return None, {}, ["proposal is not a JSON object"]
    name = normalize_strategy_name(proposal.get("strategy"))
    if name is None:
        return (
            None,
            {},
            [
                f"unknown strategy {proposal.get('strategy')!r}; "
                f"allowed: {sorted(STRATEGY_REGISTRY)}"
            ],
        )
    if name == "buy_and_hold":
        return name, {}, []
    raw_params = proposal.get("params") or {}
    if not isinstance(raw_params, dict):
        return None, {}, ["params must be a JSON object"]
    specs = PARAM_SPECS[name]
    clean: dict = {}
    for pname, spec in specs.items():
        if pname not in raw_params:
            errors.append(f"missing param {pname!r}")
            continue
        val = _coerce(raw_params[pname], spec)
        if val is None:
            errors.append(
                f"param {pname!r}={raw_params[pname]!r} is not a valid {spec.type.__name__}"
            )
            continue
        if not (spec.min <= val <= spec.max):
            errors.append(f"param {pname!r}={val} out of range [{spec.min}, {spec.max}]")
            continue
        clean[pname] = val
    if errors:
        return None, {}, errors
    for check in CROSS_PARAM_CONSTRAINTS.get(name, []):
        err = check(clean)
        if err:
            return None, {}, [err]
    return name, clean, []
