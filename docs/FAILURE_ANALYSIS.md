# Failure analysis

## Invalid model output

**Failure:** The provider returns prose, malformed JSON, an unknown strategy or missing parameters.

**Control:** tolerant JSON extraction followed by strict registry and parameter validation; one configured retry, then grid fallback.

**Remaining risk:** a valid but poor candidate can still pass structural validation and must be rejected by backtest criteria.

## Repeated proposals

**Failure:** The model proposes a strategy/parameter combination already evaluated.

**Control:** canonical keys normalize numeric representations and reject duplicates; unused grid candidates fill the round.

**Remaining risk:** semantically similar but numerically different proposals may still add little information.

## Provider unavailable or slow

**Failure:** Ollama is not running, the remote endpoint times out, or credentials are missing.

**Control:** provider errors are normalized and the loop continues deterministically.

**Remaining risk:** AI critique/report sections may be absent, which is surfaced rather than fabricated.

## Data failure

**Failure:** yfinance is unavailable, the ticker has insufficient history, or CSV columns are invalid.

**Control:** support local CSV, validate usable data, record errors and skip invalid experiments.

**Remaining risk:** upstream adjusted-price changes and survivorship bias require separate data governance.

## Backtest misuse

**Failure:** A high historical metric is interpreted as a future-return promise.

**Control:** train/test validation, costs, slippage, explicit limitations and no broker execution.

**Remaining risk:** overfitting, regime change and multiple testing cannot be eliminated by this prototype.
