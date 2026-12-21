# Copyright (C) 2026 luke russo

"""Test request timeout plumbing through model configuration and completion creation."""

import asyncio
from typing import Any

import litellm
import pytest
from graphrag_llm.completion.completion_factory import (
    completion_factory,
    create_completion,
)
from graphrag_llm.completion.lite_llm_completion import _create_base_completions
from graphrag_llm.config import ModelConfig


def _model_config(**kwargs: Any) -> ModelConfig:
    """Create a valid LiteLLM model config for timeout tests."""
    return ModelConfig(
        model_provider="openai",
        model="gpt-4o",
        api_key="NOT_A_REAL_API_KEY",
        **kwargs,
    )


def test_model_config_parses_request_timeout() -> None:
    """Test that request_timeout is parsed as a field instead of an extra."""
    config = _model_config(request_timeout=600)

    assert config.request_timeout == pytest.approx(600.0)
    assert "request_timeout" not in (config.model_extra or {})
    assert _model_config().request_timeout is None


def test_create_completion_forwards_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that the completion factory forwards request_timeout as timeout."""
    captured: dict[str, Any] = {}
    sentinel: Any = object()
    tokenizer: Any = object()

    def fake_create(strategy: str, init_args: dict[str, Any] | None = None) -> Any:
        """Capture the init args passed to the completion factory."""
        captured["strategy"] = strategy
        captured["init_args"] = init_args or {}
        return sentinel

    monkeypatch.setattr(completion_factory, "create", fake_create)

    result = create_completion(
        _model_config(request_timeout=600),
        tokenizer=tokenizer,
    )

    assert result is sentinel
    assert captured["init_args"]["timeout"] == pytest.approx(600.0)

    captured.clear()
    result = create_completion(
        _model_config(),
        tokenizer=tokenizer,
    )

    assert result is sentinel
    assert "timeout" not in captured["init_args"]


def test_create_base_completions_includes_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a configured timeout is included in the litellm base args."""
    captured: dict[str, Any] = {}

    def fake_completion(**kwargs: Any) -> list[Any]:
        """Capture the kwargs passed to litellm.completion."""
        captured.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "completion", fake_completion)

    completion, _ = _create_base_completions(
        model_config=_model_config(),
        drop_unsupported_params=True,
        azure_cognitive_services_audience="https://cognitiveservices.azure.com/.default",
        timeout=600.0,
    )
    completion(messages=[{"role": "user", "content": "hi"}])

    assert captured["timeout"] == pytest.approx(600.0)


def test_create_base_completions_uses_model_config_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that model_config.request_timeout is used when no timeout is passed."""
    captured: dict[str, Any] = {}

    def fake_completion(**kwargs: Any) -> list[Any]:
        """Capture the kwargs passed to litellm.completion."""
        captured.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "completion", fake_completion)

    completion, _ = _create_base_completions(
        model_config=_model_config(request_timeout=600),
        drop_unsupported_params=True,
        azure_cognitive_services_audience="https://cognitiveservices.azure.com/.default",
    )
    completion(messages=[{"role": "user", "content": "hi"}])

    assert captured["timeout"] == pytest.approx(600.0)


def test_create_base_completions_omits_timeout_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that timeout is omitted from the litellm base args when unset."""
    captured: dict[str, Any] = {}

    def fake_completion(**kwargs: Any) -> list[Any]:
        """Capture the kwargs passed to litellm.completion."""
        captured.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "completion", fake_completion)

    completion, _ = _create_base_completions(
        model_config=_model_config(),
        drop_unsupported_params=True,
        azure_cognitive_services_audience="https://cognitiveservices.azure.com/.default",
    )
    completion(messages=[{"role": "user", "content": "hi"}])

    assert "timeout" not in captured


async def test_create_base_completions_async_includes_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that a configured timeout reaches litellm.acompletion."""
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> list[Any]:
        """Capture the kwargs passed to litellm.acompletion."""
        captured.update(kwargs)
        await asyncio.sleep(0)
        return []

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    _, completion_async = _create_base_completions(
        model_config=_model_config(request_timeout=600),
        drop_unsupported_params=True,
        azure_cognitive_services_audience="https://cognitiveservices.azure.com/.default",
    )
    await completion_async(messages=[{"role": "user", "content": "hi"}])

    assert captured["timeout"] == pytest.approx(600.0)
