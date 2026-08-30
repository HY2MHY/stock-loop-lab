# Local demo

The demo is a local CLI workflow so that research inputs and generated files remain inspectable.

## Deterministic path

```bash
pip install -e ".[dev]"
stock-loop run --config configs/test_small.yaml
```

This downloads public daily data for one ticker, runs a small deterministic search and writes a Markdown summary, CSV results, JSONL journal and plots under `outputs/`.

## Agent path

```bash
# Start local Ollama first, or configure an Anthropic-compatible endpoint.
stock-loop run --config configs/agent.yaml
```

During a demonstration, show the configuration, one accepted or rejected iteration, the journal entry and the generated report. Do not present simulated performance as a production result.
