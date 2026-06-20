from __future__ import annotations

import asyncio
import unittest

from nim_fusion.config import FusionConfig
from nim_fusion.fusion import FusionEngine


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def chat(self, *, model, messages, temperature, max_tokens):
        self.calls.append(model)
        if model == "bad-model":
            raise RuntimeError("temporary model outage")
        if messages[0]["content"].startswith("You are the judge"):
            return "1. Final Answer\nSynthesized answer.\n\n2. Consensus\nShared point."
        return f"Answer from {model}"


class FusionEngineTests(unittest.TestCase):
    def test_fusion_collects_experts_and_synthesizes(self) -> None:
        config = FusionConfig(
            api_key="test",
            models=["model-a", "model-b"],
            judge_model="judge-model",
        )
        client = FakeClient()
        result = asyncio.run(FusionEngine(config, client).run("Explain Fusion."))

        self.assertTrue(result.final_answer.startswith("1. Final Answer"))
        self.assertEqual(result.successful_models, ["model-a", "model-b"])
        self.assertEqual(set(client.calls), {"model-a", "model-b", "judge-model"})

    def test_fusion_keeps_working_when_one_expert_fails(self) -> None:
        config = FusionConfig(
            api_key="test",
            models=["model-a", "bad-model"],
            judge_model="judge-model",
        )
        result = asyncio.run(FusionEngine(config, FakeClient()).run("Explain routing."))

        self.assertEqual(result.successful_models, ["model-a"])
        self.assertFalse(result.model_results[1].ok)
        self.assertIn("temporary model outage", result.model_results[1].error or "")


if __name__ == "__main__":
    unittest.main()
