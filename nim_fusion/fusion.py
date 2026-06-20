from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone

from .client import ChatClient, NvidiaNimChatClient
from .config import FusionConfig


EXPERT_SYSTEM_PROMPT = """You are one expert in a multi-model Fusion panel.
Answer the user's request independently. Be accurate, concrete, and concise.
Do not mention that other models exist. Include assumptions and caveats when useful."""

JUDGE_SYSTEM_PROMPT = """You are the judge and synthesizer in a Fusion-style model ensemble.
You will receive the user's prompt and several independent model answers.
Compare the answers, identify consensus, contradictions, coverage gaps, and unique insights,
then produce the best final response. Do not blindly average the answers; prefer the answer
that is best supported and explain uncertainty clearly."""


@dataclass(frozen=True)
class ModelResult:
    model: str
    content: str
    ok: bool
    error: str | None = None


@dataclass(frozen=True)
class FusionResult:
    prompt: str
    final_answer: str
    model_results: list[ModelResult]
    judge_model: str
    created_at: str

    @property
    def successful_models(self) -> list[str]:
        return [result.model for result in self.model_results if result.ok]


class FusionEngine:
    def __init__(self, config: FusionConfig, client: ChatClient | None = None):
        self.config = config
        self.client = client or NvidiaNimChatClient(config)

    async def run(self, prompt: str) -> FusionResult:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty.")

        expert_results = await self._ask_experts(prompt)
        usable_results = [result for result in expert_results if result.ok and result.content]
        if not usable_results:
            errors = "; ".join(
                f"{result.model}: {result.error or 'empty response'}"
                for result in expert_results
            )
            raise RuntimeError(f"All expert models failed. {errors}")

        final_answer = await self._synthesize(prompt, usable_results, expert_results)
        return FusionResult(
            prompt=prompt,
            final_answer=final_answer,
            model_results=expert_results,
            judge_model=self.config.judge_model,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    async def _ask_experts(self, prompt: str) -> list[ModelResult]:
        tasks = [self._ask_one_expert(model, prompt) for model in self.config.models]
        return await asyncio.gather(*tasks)

    async def _ask_one_expert(self, model: str, prompt: str) -> ModelResult:
        try:
            content = await self.client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": EXPERT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.config.expert_temperature,
                max_tokens=self.config.max_tokens,
            )
            return ModelResult(model=model, content=content, ok=True)
        except Exception as exc:
            return ModelResult(model=model, content="", ok=False, error=str(exc))

    async def _synthesize(
        self,
        prompt: str,
        usable_results: list[ModelResult],
        all_results: list[ModelResult],
    ) -> str:
        panel_text = "\n\n".join(
            f"=== {result.model} ===\n{result.content}" for result in usable_results
        )
        failed_text = "\n".join(
            f"- {result.model}: {result.error}" for result in all_results if not result.ok
        )
        user_message = f"""Original user prompt:
{prompt}

Independent model answers:
{panel_text}

Models that failed or returned unusable output:
{failed_text or "None"}

Write the final answer using this structure:
1. Final Answer
2. Consensus
3. Disagreements or Uncertainty
4. Useful Unique Insights"""

        try:
            return await self.client.chat(
                model=self.config.judge_model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.config.judge_temperature,
                max_tokens=self.config.max_tokens,
            )
        except Exception as exc:
            return self._fallback_synthesis(prompt, usable_results, exc)

    @staticmethod
    def _fallback_synthesis(
        prompt: str,
        usable_results: list[ModelResult],
        synthesis_error: Exception,
    ) -> str:
        joined = "\n\n".join(
            f"## {result.model}\n{result.content}" for result in usable_results
        )
        return f"""1. Final Answer
The synthesizer model failed, so the software is returning the collected expert answers directly.

2. Consensus
Automatic consensus was unavailable because synthesis failed.

3. Disagreements or Uncertainty
Synthesis error: {synthesis_error}

4. Useful Unique Insights
Original prompt: {prompt}

Collected expert answers:
{joined}"""
