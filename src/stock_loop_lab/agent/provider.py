"""LLM provider abstraction: Ollama (plain HTTP), Anthropic (optional SDK), None (offline).

Provider resolution follows the config:

- ``auto`` (default): try the Anthropic-compatible relay first (SDK installed +
  env configured), then probe local Ollama, then fall back to NoneProvider.
- ``ollama`` / ``anthropic``: explicit mode — a failure here is loud, not silent.
- ``none``: never touch the network.

``get_provider`` only probes the network for ``auto``/``ollama`` modes; the
default agent-disabled path never calls it.
"""

from __future__ import annotations

import os
import warnings
from abc import ABC, abstractmethod
from typing import Any, Optional

import requests


class LLMError(Exception):
    """Base error for all LLM interactions."""


class LLMTimeoutError(LLMError):
    """Provider call exceeded the timeout."""


class LLMResponseError(LLMError):
    """Provider returned non-200 / malformed / empty content."""


class ProviderUnavailableError(LLMError):
    """No usable provider (SDK missing, server down, explicit none)."""


class LLMProvider(ABC):
    """Minimal text-completion contract every provider implements."""

    name: str = "base"

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the assistant's text reply. Raise LLMError on any failure."""
        raise NotImplementedError


class NoneProvider(LLMProvider):
    """No-op provider so the whole system works fully offline."""

    name = "none"

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise ProviderUnavailableError("no LLM provider configured/available")


class OllamaProvider(LLMProvider):
    """Plain HTTP to the Ollama /api/chat endpoint (no ollama SDK dependency)."""

    name = "ollama"

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.3,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": self.temperature},
                },
                timeout=self.timeout_s,
            )
        except requests.Timeout as e:
            raise LLMTimeoutError(f"ollama timeout after {self.timeout_s}s") from e
        except requests.RequestException as e:
            raise LLMResponseError(f"ollama request failed: {e}") from e
        if resp.status_code != 200:
            raise LLMResponseError(f"ollama HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            content = resp.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as e:
            raise LLMResponseError(f"ollama malformed response: {e}") from e
        if not content or not content.strip():
            raise LLMResponseError("ollama returned empty content")
        return content.strip()


class AnthropicProvider(LLMProvider):
    """Anthropic-compatible relay via the optional `anthropic` SDK (lazy import).

    Honours the environment's ANTHROPIC_AUTH_TOKEN / ANTHROPIC_BASE_URL /
    ANTHROPIC_MODEL, so it works with relays (e.g. a proxy to other models).
    """

    name = "anthropic"

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.3,
        timeout_s: float = 60.0,
        max_tokens: int = 1024,
    ) -> None:
        try:
            import anthropic  # optional dependency: pip install -e ".[llm]"
        except ImportError as e:
            raise ProviderUnavailableError(
                "anthropic SDK not installed; run: pip install -e '.[llm]'"
            ) from e
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or "claude-sonnet-4-5"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(
            auth_token=os.environ.get("ANTHROPIC_AUTH_TOKEN"),
            base_url=os.environ.get("ANTHROPIC_BASE_URL") or None,
            timeout=timeout_s,
        )

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        try:
            msg = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
        except Exception as e:  # SDK raises anthropic.APIError etc.
            raise LLMResponseError(f"anthropic call failed: {type(e).__name__}: {e}") from e
        parts = [b.text for b in msg.content if getattr(b, "type", "") == "text"]
        text = "".join(parts).strip()
        if not text:
            raise LLMResponseError("anthropic returned empty content")
        return text


def _ollama_probe(base_url: str, timeout_s: float = 2.0) -> bool:
    """Quick reachability check for the Ollama server. Only network touch of get_provider."""
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_s)
        return r.status_code == 200
    except requests.RequestException:
        return False


def get_provider(llm_cfg: Any) -> LLMProvider:
    """Resolve a provider from an LLMConfig object.

    ``auto`` = anthropic first (if SDK + env present), then ollama probe, then
    NoneProvider. Explicit modes raise/warn on failure rather than silently
    degrading.
    """
    if not llm_cfg.allow_llm:
        return NoneProvider()
    mode = llm_cfg.provider
    if mode == "none":
        return NoneProvider()
    if mode in ("auto", "anthropic"):
        try:
            return AnthropicProvider(
                model=llm_cfg.anthropic_model or None,
                temperature=llm_cfg.temperature,
                timeout_s=llm_cfg.timeout_s,
                max_tokens=llm_cfg.max_tokens,
            )
        except ProviderUnavailableError:
            if mode == "anthropic":
                raise  # explicit mode: config error should be loud
    if mode in ("auto", "ollama"):
        if _ollama_probe(llm_cfg.ollama_base_url):
            return OllamaProvider(
                model=llm_cfg.ollama_model,
                base_url=llm_cfg.ollama_base_url,
                temperature=llm_cfg.temperature,
                timeout_s=llm_cfg.timeout_s,
            )
        if mode == "ollama":
            warnings.warn(
                f"ollama not reachable at {llm_cfg.ollama_base_url}; using NoneProvider"
            )
    return NoneProvider()


def complete_with_retry(
    provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
    attempts: int = 2,
) -> str:
    """Call provider.complete, retrying on LLMError. Raises the last error."""
    last_err: Optional[LLMError] = None
    for _ in range(max(1, attempts)):
        try:
            return provider.complete(system_prompt, user_prompt)
        except LLMError as e:
            last_err = e
    assert last_err is not None
    raise last_err
