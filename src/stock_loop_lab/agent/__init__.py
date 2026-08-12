"""AI agent layer for stock-loop-lab.

Provides a pluggable LLM provider abstraction (Ollama over HTTP, Anthropic via
the optional SDK, and a no-op provider for fully offline operation), tolerant
JSON parsing, strategy validation against the EXISTING registry families, and
agentic proposal generation.

The agent never generates or executes arbitrary code: LLM output is mapped to
the existing strategy registry with typed, range-constrained parameters only.
"""

from stock_loop_lab.agent.provider import (
    LLMError,
    LLMProvider,
    LLMResponseError,
    LLMTimeoutError,
    NoneProvider,
    ProviderUnavailableError,
    complete_with_retry,
    get_provider,
)

__all__ = [
    "LLMError",
    "LLMProvider",
    "LLMResponseError",
    "LLMTimeoutError",
    "NoneProvider",
    "ProviderUnavailableError",
    "complete_with_retry",
    "get_provider",
]
