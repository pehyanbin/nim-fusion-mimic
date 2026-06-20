from __future__ import annotations

import os
from dataclasses import dataclass, field


DEFAULT_MODELS = [
    "qwen/qwen3.5-397b-a17b",
    "openai/gpt-oss-120b",
    "deepseek-ai/deepseek-v4-flash",
    "google/gemma-4-31b-it",
]

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"


@dataclass(frozen=True)
class FusionConfig:
    """Runtime settings for the Fusion-style workflow."""

    api_key: str | None = None
    base_url: str = DEFAULT_BASE_URL
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    judge_model: str = "openai/gpt-oss-120b"
    expert_temperature: float = 0.7
    judge_temperature: float = 0.2
    max_tokens: int = 2048
    timeout_seconds: float = 120.0

    @classmethod
    def from_env(cls) -> "FusionConfig":
        return cls(
            api_key=os.getenv("NVIDIA_API_KEY"),
            base_url=os.getenv("NVIDIA_BASE_URL", DEFAULT_BASE_URL),
            judge_model=os.getenv("NIM_FUSION_JUDGE", "openai/gpt-oss-120b"),
        )

    def require_api_key(self) -> str:
        if not self.api_key:
            raise RuntimeError(
                "Missing NVIDIA_API_KEY. Set it in your environment before running the app."
            )
        return self.api_key
