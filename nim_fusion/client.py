from __future__ import annotations

from typing import Protocol

from .config import FusionConfig


class ChatClient(Protocol):
    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        ...


class NvidiaNimChatClient:
    """Thin wrapper around NVIDIA's OpenAI-compatible hosted NIM endpoint."""

    def __init__(self, config: FusionConfig):
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for NVIDIA NIM calls. "
                "Install it with: pip install openai"
            ) from exc

        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.require_api_key(),
            timeout=config.timeout_seconds,
        )

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        completion = await self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        message = completion.choices[0].message
        reasoning = getattr(message, "reasoning_content", None)
        content = message.content or ""
        if reasoning:
            return f"[Reasoning summary]\n{reasoning}\n\n[Answer]\n{content}".strip()
        return content.strip()
