# NIM Fusion Mimic

This is a small Fusion-style app for NVIDIA NIM APIs. It does not merge model weights. Instead, it mimics the public idea behind Fusion systems:

1. Send the same prompt to several models in parallel.
2. Collect their independent answers.
3. Ask a judge model to compare the answers.
4. Produce one synthesized final response.

The default expert panel uses the four models you requested:

- `qwen/qwen3.5-397b-a17b`
- `openai/gpt-oss-120b`
- `deepseek-ai/deepseek-v4-flash`
- `google/gemma-4-31b-it`

The default judge model is `openai/gpt-oss-120b`.

## Setup

Install Python 3.10 or newer, then run:

```bash
cd nim-fusion-mimic
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Set your NVIDIA API key:

```bash
export NVIDIA_API_KEY="nvapi-your-key-here"
```

You can also copy `.env.example` to `.env` and place the key there.

## Run

```bash
nim-fusion "Explain mixture of experts vs Fusion models in simple terms."
```

Save the full transcript:

```bash
nim-fusion "Design a study plan for AI engineering." --save fusion-run.json
```

Print the full JSON result:

```bash
nim-fusion "Compare RustDesk and AnyDesk for office support." --json
```

Use a different judge model:

```bash
nim-fusion "Review this architecture idea..." --judge qwen/qwen3.5-397b-a17b
```

Use a smaller custom panel:

```bash
nim-fusion "Explain this code" \
  --model openai/gpt-oss-120b \
  --model deepseek-ai/deepseek-v4-flash
```

## How It Works

`FusionEngine.run()` starts four expert calls concurrently. Each model receives the same user prompt with a system message telling it to answer independently. After the expert answers return, the judge model receives:

- the original prompt,
- each model's answer,
- any model errors,
- synthesis instructions.

The judge is asked to produce:

1. Final Answer
2. Consensus
3. Disagreements or Uncertainty
4. Useful Unique Insights

If one expert model fails, the app still continues with the remaining models. If the judge fails, the app returns the collected expert answers with an error note.

## Test Without Calling NVIDIA

```bash
python -m unittest discover -s tests -v
```

The tests use a fake client, so they do not need an API key and do not call any paid model endpoint.

## Files

- `nim_fusion/config.py` - model list and API settings
- `nim_fusion/client.py` - NVIDIA NIM OpenAI-compatible client
- `nim_fusion/fusion.py` - parallel expert calls and judge synthesis
- `nim_fusion/cli.py` - command-line interface
- `tests/test_fusion.py` - mocked orchestration tests
