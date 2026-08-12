"""Tests for the LLM provider layer (all hermetic — no network)."""

import sys

import pytest
import requests

from stock_loop_lab.agent.provider import (
    AnthropicProvider,
    LLMResponseError,
    LLMTimeoutError,
    NoneProvider,
    OllamaProvider,
    ProviderUnavailableError,
    complete_with_retry,
    get_provider,
)
from stock_loop_lab.config import LLMConfig


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text="", raise_on=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.raise_on = raise_on

    def json(self):
        if self.raise_on:
            raise self.raise_on
        return self._payload


class TestGetProvider:
    def test_allow_llm_false_is_none_provider_no_network(self, monkeypatch):
        """allow_llm=False must return NoneProvider WITHOUT any network probe."""
        probed = []
        monkeypatch.setattr("stock_loop_lab.agent.provider._ollama_probe", lambda *a: probed.append(1) or True)
        p = get_provider(LLMConfig(allow_llm=False))
        assert isinstance(p, NoneProvider)
        assert probed == []

    def test_explicit_none(self, monkeypatch):
        monkeypatch.setattr("stock_loop_lab.agent.provider._ollama_probe", lambda *a: True)
        p = get_provider(LLMConfig(provider="none"))
        assert isinstance(p, NoneProvider)

    def test_explicit_ollama_unreachable_warns(self, monkeypatch):
        monkeypatch.setattr("stock_loop_lab.agent.provider._ollama_probe", lambda *a: False)
        with pytest.warns(UserWarning):
            p = get_provider(LLMConfig(provider="ollama"))
        assert isinstance(p, NoneProvider)

    def test_explicit_ollama_reachable(self, monkeypatch):
        monkeypatch.setattr("stock_loop_lab.agent.provider._ollama_probe", lambda *a: True)
        p = get_provider(LLMConfig(provider="ollama", ollama_model="qwen2.5:3b"))
        assert isinstance(p, OllamaProvider)
        assert p.model == "qwen2.5:3b"

    def test_explicit_anthropic_without_sdk_raises(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "anthropic", None)  # blocks `import anthropic`
        with pytest.raises(ProviderUnavailableError):
            get_provider(LLMConfig(provider="anthropic"))

    def test_auto_with_nothing_available_falls_back_to_none(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "anthropic", None)
        monkeypatch.setattr("stock_loop_lab.agent.provider._ollama_probe", lambda *a: False)
        p = get_provider(LLMConfig(provider="auto"))
        assert isinstance(p, NoneProvider)

    def test_auto_uses_ollama_when_anthropic_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "anthropic", None)
        monkeypatch.setattr("stock_loop_lab.agent.provider._ollama_probe", lambda *a: True)
        p = get_provider(LLMConfig(provider="auto"))
        assert isinstance(p, OllamaProvider)


class TestOllamaProviderHTTP:
    def _provider(self):
        return OllamaProvider(model="qwen2.5:3b", base_url="http://localhost:11434", timeout_s=1.0)

    def test_success(self, monkeypatch):
        def fake_post(url, **kwargs):
            assert url == "http://localhost:11434/api/chat"
            assert kwargs["json"]["model"] == "qwen2.5:3b"
            assert not kwargs["json"]["stream"]
            return FakeResponse(200, {"message": {"content": '{"ok": true}'}})

        monkeypatch.setattr("stock_loop_lab.agent.provider.requests.post", fake_post)
        out = self._provider().complete("sys", "usr")
        assert out == '{"ok": true}'

    def test_timeout(self, monkeypatch):
        def fake_post(url, **kwargs):
            raise requests.Timeout("slow")

        monkeypatch.setattr("stock_loop_lab.agent.provider.requests.post", fake_post)
        with pytest.raises(LLMTimeoutError):
            self._provider().complete("sys", "usr")

    def test_http_500(self, monkeypatch):
        def fake_post(url, **kwargs):
            return FakeResponse(500, {}, text="boom")

        monkeypatch.setattr("stock_loop_lab.agent.provider.requests.post", fake_post)
        with pytest.raises(LLMResponseError, match="500"):
            self._provider().complete("sys", "usr")

    def test_malformed_json(self, monkeypatch):
        def fake_post(url, **kwargs):
            return FakeResponse(200, {"wrong": "shape"})

        monkeypatch.setattr("stock_loop_lab.agent.provider.requests.post", fake_post)
        with pytest.raises(LLMResponseError):
            self._provider().complete("sys", "usr")

    def test_empty_content(self, monkeypatch):
        def fake_post(url, **kwargs):
            return FakeResponse(200, {"message": {"content": "   "}})

        monkeypatch.setattr("stock_loop_lab.agent.provider.requests.post", fake_post)
        with pytest.raises(LLMResponseError, match="empty"):
            self._provider().complete("sys", "usr")


class TestCompleteWithRetry:
    def test_retries_then_raises(self):
        class AlwaysFail:
            name = "failing"
            n = 0

            def complete(self, s, u):
                AlwaysFail.n += 1
                raise LLMResponseError("nope")

        with pytest.raises(LLMResponseError):
            complete_with_retry(AlwaysFail(), "s", "u", attempts=2)
        assert AlwaysFail.n == 2

    def test_succeeds_on_second_attempt(self):
        class Flaky:
            name = "flaky"
            n = 0

            def complete(self, s, u):
                Flaky.n += 1
                if Flaky.n == 1:
                    raise LLMResponseError("first try fails")
                return "ok"

        assert complete_with_retry(Flaky(), "s", "u", attempts=2) == "ok"
        assert Flaky.n == 2


class TestAnthropicProviderConstruction:
    def test_missing_sdk_raises(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "anthropic", None)
        with pytest.raises(ProviderUnavailableError, match="anthropic SDK"):
            AnthropicProvider()
