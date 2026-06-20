from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .config import DEFAULT_MODELS, FusionConfig
from .fusion import FusionEngine, FusionResult


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        import os

        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nim-fusion",
        description="Ask several NVIDIA NIM models in parallel, then synthesize one Fusion-style answer.",
    )
    parser.add_argument("prompt", nargs="*", help="Prompt to send to the model panel.")
    parser.add_argument("--prompt-file", type=Path, help="Read the prompt from a text file.")
    parser.add_argument("--json", action="store_true", help="Print full JSON output.")
    parser.add_argument("--save", type=Path, help="Save the full run as a JSON transcript.")
    parser.add_argument(
        "--judge",
        default=None,
        help="Model used for synthesis. Defaults to openai/gpt-oss-120b.",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="Override the expert model list. Use this option multiple times.",
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    return parser


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return args.prompt_file.read_text(encoding="utf-8").strip()
    return " ".join(args.prompt).strip()


def _result_to_dict(result: FusionResult) -> dict[str, object]:
    return {
        "prompt": result.prompt,
        "final_answer": result.final_answer,
        "judge_model": result.judge_model,
        "successful_models": result.successful_models,
        "created_at": result.created_at,
        "model_results": [
            {
                "model": item.model,
                "ok": item.ok,
                "content": item.content,
                "error": item.error,
            }
            for item in result.model_results
        ],
    }


async def async_main(argv: list[str] | None = None) -> int:
    _load_dotenv(Path(".env"))
    parser = build_parser()
    args = parser.parse_args(argv)
    prompt = _read_prompt(args)
    if not prompt:
        parser.error("Please provide a prompt or --prompt-file.")

    base_config = FusionConfig.from_env()
    config = FusionConfig(
        api_key=base_config.api_key,
        base_url=base_config.base_url,
        models=args.models or list(DEFAULT_MODELS),
        judge_model=args.judge or base_config.judge_model,
        max_tokens=args.max_tokens,
    )
    result = await FusionEngine(config).run(prompt)
    payload = _result_to_dict(result)

    if args.save:
        args.save.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(result.final_answer)
        failed = [item for item in result.model_results if not item.ok]
        if failed:
            print("\nModels that failed:")
            for item in failed:
                print(f"- {item.model}: {item.error}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(async_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
