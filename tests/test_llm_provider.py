"""Tests for LLM provider abstraction, credentials, Ollama tool errors, and cloud consent."""

import json
import pytest

from config import AppConfig, ProviderKind
from llm_provider import (
    ChatMessage,
    CloudConsentError,
    LLMAPIError,
    MissingCredentialsError,
    OllamaProvider,
    OpenAICompatibleProvider,
    UnsupportedToolCallingError,
    create_llm_provider,
)


def test_cloud_provider_blocks_transmission_without_consent() -> None:
    """Cloud provider must refuse to send data if consent_granted is False."""
    network_called = False

    def fail_post(*_args: object) -> tuple[int, str]:
        nonlocal network_called
        network_called = True
        return 200, "{}"

    provider = OpenAICompatibleProvider(
        model_name="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="sk-test-token",
        consent_granted=False,
        http_post_fn=fail_post,
    )

    with pytest.raises(CloudConsentError):
        provider.generate([ChatMessage(role="user", content="How much RAM do I have?")], [])

    assert network_called is False


def test_cloud_provider_requires_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing environment API key raises MissingCredentialsError before calling API."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("HARDWARE_QA_PROVIDER", "cloud_openai")
    monkeypatch.setenv("HARDWARE_QA_CLOUD_CONSENT", "true")

    config = AppConfig.from_env()
    provider = create_llm_provider(config, http_post_fn=lambda *_a: (200, "{}"))

    with pytest.raises(MissingCredentialsError):
        provider.generate([ChatMessage(role="user", content="CPU info?")], [])


def test_cloud_provider_parses_tool_calls_with_consent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cloud provider sends tool schema and parses OpenAI-format tool_calls when consented."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-from-env")
    monkeypatch.setenv("HARDWARE_QA_PROVIDER", "cloud_openai")
    monkeypatch.setenv("HARDWARE_QA_CLOUD_CONSENT", "true")

    captured: dict[str, object] = {}

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, object], _t: float) -> tuple[int, str]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return 200, json.dumps({
            "model": "gpt-4o-mini",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_memory_info", "arguments": "{}"},
                    }],
                },
            }],
        })

    config = AppConfig.from_env()
    provider = create_llm_provider(config, http_post_fn=fake_post)
    resp = provider.generate(
        [ChatMessage(role="user", content="How much RAM do I have?")],
        [{"type": "function", "function": {"name": "get_memory_info"}}],
    )

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key-from-env"  # type: ignore[index]
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_memory_info"


def test_ollama_provider_detects_unsupported_tool_calling_model() -> None:
    """Ollama HTTP 400 saying model does not support tools raises UnsupportedToolCallingError."""
    def fake_post(*_args: object) -> tuple[int, str]:
        return 400, json.dumps({"error": "registry.ollama.ai/library/llama2:latest does not support tools"})

    provider = OllamaProvider(model_name="llama2", http_post_fn=fake_post)
    assert provider.is_local is True

    with pytest.raises(UnsupportedToolCallingError):
        provider.generate([ChatMessage(role="user", content="CPU?")], [])


def test_ollama_provider_blocks_remote_url_without_consent() -> None:
    """Non-localhost Ollama URL is treated as remote and blocked unless consented."""
    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="https://remote-ollama.example.com",
        consent_granted=False,
    )
    assert provider.is_local is False
    with pytest.raises(CloudConsentError):
        provider.generate([ChatMessage(role="user", content="CPU?")], [])


def test_ollama_provider_parses_tool_calls_and_handles_malformed_response() -> None:
    """Local Ollama provider parses dict tool_calls and wraps malformed API JSON in LLMAPIError."""
    ok_provider = OllamaProvider(
        model_name="qwen2.5:7b",
        http_post_fn=lambda *_a: (
            200,
            json.dumps({
                "model": "qwen2.5:7b",
                "done_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "get_cpu_info", "arguments": {}}}],
                },
            }),
        ),
    )
    resp = ok_provider.generate([ChatMessage(role="user", content="Which processor?")], [])
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_cpu_info"

    bad_provider = OllamaProvider(
        model_name="qwen2.5:7b",
        http_post_fn=lambda *_a: (200, "not json"),
    )
    with pytest.raises(LLMAPIError):
        bad_provider.generate([ChatMessage(role="user", content="Which processor?")], [])
