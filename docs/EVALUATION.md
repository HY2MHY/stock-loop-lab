# Evaluation

## Current evidence

Run:

```bash
pytest -q
```

The current repository collects 160 automated tests. Coverage includes:

- indicators and nine registered strategies;
- signal timing, transaction costs and slippage;
- performance metrics and train/test validation;
- LLM response parsing and provider failures;
- strategy aliases, parameter types, ranges and cross-parameter constraints;
- duplicate proposal rejection and deterministic fallback;
- journal, report and AI-insight generation.

## What this does not prove

Passing tests does not prove that a strategy is profitable, robust to regime changes, or free from data-mining bias. No return, Sharpe ratio or drawdown figure is presented as a general project result because each depends on the selected data, period and configuration.

## Next evaluation

| Question | Proposed comparison | Metric |
|---|---|---|
| Does Agent search reduce wasted trials? | Agent vs fixed grid under the same iteration budget | valid proposals, accepted candidates, best test metric |
| Is the Agent reliable? | malformed, duplicate, out-of-range and timeout cases | rejection rate, fallback rate, run completion rate |
| What does the LLM cost? | local Ollama vs remote compatible endpoint | latency, tokens, estimated API cost |
| Does a candidate generalize? | rolling and walk-forward windows | out-of-sample stability and drawdown |

Any future result should record the data source, ticker universe, date range, configuration and random/model settings.
