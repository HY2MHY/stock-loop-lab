"""Configuration models for stock-loop-lab.

Uses pydantic for validation and defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "stock-loop-lab"


class DataConfig(BaseModel):
    source: str = "yfinance"
    tickers: list[str] = Field(default_factory=lambda: ["SPY", "QQQ", "AAPL", "MSFT"])
    start_date: str = "2018-01-01"
    end_date: Optional[str] = None
    interval: str = "1d"
    csv_dir: str = "data"


class BacktestConfig(BaseModel):
    initial_capital: float = 100_000.0
    transaction_cost_bps: float = 5.0
    slippage_bps: float = 5.0
    risk_free_rate: float = 0.02


class ValidationConfig(BaseModel):
    train_ratio: float = 0.7
    min_test_sharpe: float = 0.2
    max_drawdown_limit: float = -0.35
    min_trades: int = 3
    require_positive_test_cagr: bool = True


class LoopConfig(BaseModel):
    max_iterations: int = 100
    patience: int = 25
    top_n_reports: int = 5


class SmaCrossoverConfig(BaseModel):
    enabled: bool = True
    fast_windows: list[int] = Field(default_factory=lambda: [10, 20, 50])
    slow_windows: list[int] = Field(default_factory=lambda: [50, 100, 200])


class RsiMeanReversionConfig(BaseModel):
    enabled: bool = True
    windows: list[int] = Field(default_factory=lambda: [10, 14, 21])
    oversold_levels: list[int] = Field(default_factory=lambda: [25, 30, 35])
    exit_levels: list[int] = Field(default_factory=lambda: [50, 55, 60])


class RsiSmaStopConfig(BaseModel):
    """RSI mean reversion with an SMA trend-stop exit (off by default)."""

    enabled: bool = False
    windows: list[int] = Field(default_factory=lambda: [14])
    oversold_levels: list[int] = Field(default_factory=lambda: [30])
    exit_levels: list[int] = Field(default_factory=lambda: [55])
    sma_stop_windows: list[int] = Field(default_factory=lambda: [20])


class MomentumConfig(BaseModel):
    enabled: bool = True
    lookback_windows: list[int] = Field(default_factory=lambda: [20, 60, 120])
    holding_filters: list[float] = Field(default_factory=lambda: [0.0])


class MomentumVolumeConfig(BaseModel):
    """Momentum + volume-surge entry confirmation (off by default)."""

    enabled: bool = False
    lookback_windows: list[int] = Field(default_factory=lambda: [20])
    holding_filters: list[float] = Field(default_factory=lambda: [0.1])
    volume_ratios: list[float] = Field(default_factory=lambda: [1.5])


class EmaStackConfig(BaseModel):
    """EMA multi-layer trend filter (e.g. 20/50/100/200), off by default."""

    enabled: bool = False
    fast_windows: list[int] = Field(default_factory=lambda: [20])
    mid_windows: list[int] = Field(default_factory=lambda: [50])
    slow_windows: list[int] = Field(default_factory=lambda: [100])
    long_windows: list[int] = Field(default_factory=lambda: [200])


class EmaCrossoverConfig(BaseModel):
    """EMA/MA golden-cross trend filter (e.g. EMA20 vs MA200), off by default."""

    enabled: bool = False
    fast_windows: list[int] = Field(default_factory=lambda: [20])
    slow_windows: list[int] = Field(default_factory=lambda: [200])


class VolatilityFilterConfig(BaseModel):
    enabled: bool = True
    sma_windows: list[int] = Field(default_factory=lambda: [50, 100, 200])
    volatility_windows: list[int] = Field(default_factory=lambda: [20, 60])
    max_volatility_levels: list[float] = Field(default_factory=lambda: [0.15, 0.25, 0.35])


class StrategiesConfig(BaseModel):
    sma_crossover: SmaCrossoverConfig = Field(default_factory=SmaCrossoverConfig)
    rsi_mean_reversion: RsiMeanReversionConfig = Field(default_factory=RsiMeanReversionConfig)
    rsi_sma_stop: RsiSmaStopConfig = Field(default_factory=RsiSmaStopConfig)
    momentum: MomentumConfig = Field(default_factory=MomentumConfig)
    momentum_volume: MomentumVolumeConfig = Field(default_factory=MomentumVolumeConfig)
    ema_stack: EmaStackConfig = Field(default_factory=EmaStackConfig)
    ema_crossover: EmaCrossoverConfig = Field(default_factory=EmaCrossoverConfig)
    volatility_filter: VolatilityFilterConfig = Field(default_factory=VolatilityFilterConfig)


class LLMConfig(BaseModel):
    """LLM provider settings for the AI agent features."""

    provider: Literal["auto", "ollama", "anthropic", "none"] = "auto"
    ollama_model: str = "qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"
    anthropic_model: str = ""  # empty -> ANTHROPIC_MODEL env -> SDK default
    temperature: float = 0.3
    timeout_s: float = 60.0
    max_tokens: int = 1024
    allow_llm: bool = True  # master switch: False -> NoneProvider everywhere


class AgentConfig(BaseModel):
    """AI agent feature toggles. enabled=False keeps the legacy deterministic loop."""

    enabled: bool = False
    enable_agentic_search: bool = False
    enable_critique: bool = False
    enable_report: bool = False
    proposals_per_round: int = 3  # K candidates per LLM search call
    history_window: int = 20  # N iterations of history shown to the LLM
    min_history_for_search: int = 5  # skip LLM proposals until this many iterations
    seed_sample_size: int = 4  # deterministic grid sample before the agentic phase
    max_proposal_retries: int = 1  # validation retries before grid fallback


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)
    strategies: StrategiesConfig = Field(default_factory=StrategiesConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from a YAML file, returning defaults if none provided."""
    if path is None:
        return AppConfig()

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(**raw)


def write_default_config(path: str | Path) -> None:
    """Write the default configuration to a YAML file."""
    cfg = AppConfig()
    raw = cfg.model_dump()
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(raw, f, default_flow_style=False, sort_keys=False)
