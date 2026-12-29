# Stock Loop Lab

[中文说明](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Evaluation](docs/EVALUATION.md) · [Failure analysis](docs/FAILURE_ANALYSIS.md)

Describe a trading idea in plain language, and Stock Loop Lab turns it into a strategy with checked parameters, backtests it, and writes a report. An LLM can suggest what to try next, but it can only pick from nine registered strategies and allowed ranges. It never writes or runs code.

**Status:** personal project and local prototype, with 160 automated tests. For research and education only, not financial advice. Past performance does not guarantee future results.

## What is this?

`stock-loop-lab` implements a controlled research loop that automates strategy discovery and validation:

```
PLAN → RUN → VALIDATE → CRITIQUE → ADJUST → REPORT
```

It is **not** a trading bot. It does not connect to broker APIs, does not place orders, and does not provide financial advice.

## Features

- Download historical data via yfinance (or load from CSV)
- Compute technical indicators (SMA, EMA, RSI, MACD, ATR, volatility, momentum) without look-ahead bias
- 9 registered strategy families, including Buy & Hold, SMA/EMA trend, RSI mean reversion, momentum, volume confirmation, and volatility filters
- Long-only daily-backtest engine with transaction costs and slippage
- Train/test split validation with rejection rules
- 14 performance and risk metrics (Sharpe, Sortino, Calmar, drawdown, turnover, etc.)
- Loop engine with JSONL journal, persistence, and early stopping
- Markdown research reports, CSV export, and equity/drawdown plots
- **AI Agent mode** (optional LLM): natural-language strategy generation,
  agentic parameter search, per-iteration AI critiques, and an AI-written
  research-insights section — via local Ollama or an Anthropic-compatible relay

## Quick Start

```bash
git clone https://github.com/HY2MHY/stock-loop-lab.git
cd stock-loop-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the loop engine (deterministic grid search)
stock-loop run --config configs/example.yaml

# Or via module
python -m stock_loop_lab.cli run --config configs/example.yaml

# Regenerate reports from journal
stock-loop report --latest

# Clean outputs
stock-loop clean-outputs
```

## AI Agent Mode

The agent features need an LLM. Two providers are supported (dual-provider):

| Provider | How to enable | Notes |
|----------|---------------|-------|
| Ollama (local) | `llm.provider: ollama` or `auto` | Plain HTTP to `localhost:11434` — no extra pip package. Default model `qwen2.5:3b`. |
| Anthropic-compatible relay | `pip install -e ".[llm]"` + `llm.provider: anthropic` or `auto` | Uses `ANTHROPIC_BASE_URL` / `ANTHROPIC_AUTH_TOKEN` env vars. |

`llm.provider: none` or `llm.allow_llm: false` keeps the system fully offline:
every agent feature degrades gracefully back to the deterministic grid loop.

```bash
# Agentic search + AI critiques + AI research report
stock-loop run --config configs/agent.yaml

# One-shot: describe a strategy in Chinese/English, get a backtest
stock-loop nl-strategy "RSI均值回归，14日窗口，超卖30买入，回到55卖出" --config configs/agent.yaml

# Regenerate reports from an existing journal with the AI insights section
stock-loop insights --config configs/agent.yaml
stock-loop report --latest --ai
```

**Safety boundary**: the LLM can only pick from the registered strategy families
with typed, range-constrained parameters — it never generates or executes
arbitrary code. Invalid/repetitive proposals are rejected with a retry and the
loop falls back to the grid, so it can never hang or crash on bad LLM output.

**Note on iteration order**: with `agent.enabled: true`, the loop seeds a small
deterministic grid sample first and then lets the LLM propose candidates; the
iteration order therefore differs from the legacy exhaustive grid. Set
`agent.enabled: false` for the exact legacy order.

## Project Structure

```
stock-loop-lab/
  README.md
  pyproject.toml
  configs/example.yaml          # Configuration
  configs/agent.yaml            # AI-agent mode configuration
  src/stock_loop_lab/
    __init__.py
    cli.py                      # CLI entry point
    config.py                   # Pydantic config models
    data.py                     # Data loading (yfinance / CSV / synthetic)
    indicators.py               # Technical indicators
    strategies.py               # Strategy signal generators
    backtest.py                 # Backtest engine
    metrics.py                  # Performance metrics
    loop_engine.py              # Loop orchestrator (static + agentic paths)
    reporting.py                # Report generation
    utils.py                    # Utilities
    agent/                      # AI agent layer
      provider.py               # LLM providers (Ollama HTTP / Anthropic / None)
      parsing.py                # Tolerant LLM-JSON extraction
      validation.py             # Strategy param validation (registry-only)
      prompts.py                # Bilingual prompt templates
      history.py                # Journal digest for the LLM
      search.py                 # ProposalGenerator + NL strategy generation
  tests/                        # pytest tests
  outputs/                      # Generated reports and plots
```

## Outputs

After a run, `outputs/` contains:

| File | Description |
|------|-------------|
| `summary.md` | Full Markdown research report |
| `results.csv` | All loop iterations as CSV |
| `loop_journal.jsonl` | Append-only JSONL journal |
| `equity_curve_*.png` | Equity curve plots |
| `drawdown_*.png` | Drawdown plots |

## Configuration

See `configs/example.yaml` for all options. Key sections:

- **data**: tickers, date range, interval, CSV fallback
- **backtest**: initial capital, costs, slippage, risk-free rate
- **validation**: train/test split, rejection thresholds
- **loop**: max iterations, patience, top-N reporting
- **strategies**: per-strategy parameter grids

## Offline / CSV Mode

If yfinance is unavailable, place CSV files in the `data/` directory:

```
data/AAPL.csv   # columns: Date, Open, High, Low, Close, Volume
data/MSFT.csv
```

Set `data.source: csv` or `data.csv_dir: "data"` in config.

## Limitations

- Daily bars only (no intraday)
- Long-only strategies (no short, leverage, options)
- Fixed transaction cost and slippage estimates
- Grid search parameter optimization (exhaustive; may miss edge cases)
- Survivorship bias: only tickers that existed for the full period
- Past performance ≠ future results

## Testing

```bash
pytest
```

## License

MIT
