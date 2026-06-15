"""Thin wrapper around the vllm-metal OpenAI-compatible chat completions API."""

from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from openai import OpenAI

from deep_research.config import Settings, get_settings


class LLMClient:
    """Synchronous chat-completion client targeting a local vllm-metal server."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = OpenAI(
            base_url=self._settings.vllm_base_url,
            api_key=self._settings.vllm_api_key,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        """Run a chat completion and return the assistant's text content."""
        response = self._client.chat.completions.create(
            model=self._settings.vllm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        content = response.choices[0].message.content
        return content or ""

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Run a streaming chat completion, yielding text chunks as they arrive."""
        stream = self._client.chat.completions.create(
            model=self._settings.vllm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content  # type: ignore[union-attr]
            if delta:
                yield delta


@lru_cache
def get_llm_client() -> LLMClient:
    """Return a cached LLMClient instance."""
    return LLMClient()
