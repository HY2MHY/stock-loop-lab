# Architecture

## Component overview

```text
YAML config / CLI / natural-language request
                    │
                    ▼
             Loop Engine
          ┌─────────┴─────────┐
          │                   │
 Deterministic grid      Agent proposal layer
          │          provider → parser → validator
          └─────────┬─────────┘
                    ▼
       Strategy registry + indicators
                    ▼
        Backtest + costs + slippage
                    ▼
       Train/test validation rules
                    ▼
 JSONL journal / CSV / Markdown / plots
```

## Deterministic boundary

The LLM may return only a strategy name and parameters. `validation.py` then:

1. maps aliases to a registered strategy;
2. drops unknown fields;
3. coerces and validates types;
4. checks numeric ranges;
5. checks cross-parameter relationships;
6. rejects proposals already used.

The model cannot add Python source, import modules, access files, or call a broker. If parsing, validation or provider calls fail, the proposal generator returns no candidates and the loop fills the round from the deterministic grid.

## Data and state

- Market data comes from yfinance or local OHLCV CSV files.
- Loop state records every iteration, rejection reason, metric and error.
- `loop_journal.jsonl` is append-only and can regenerate reports.
- Generated data and reports remain local under `outputs/`.

## Security boundary

- No broker integration or order execution exists.
- Optional remote model credentials are read from environment variables.
- Local Ollama requires no cloud credential.
- `.env`, data files and generated outputs are excluded from Git.
