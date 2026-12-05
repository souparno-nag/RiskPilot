"""One real OpenRouter call through the adapter (Design §12.1, tasks T4.2).

Costs one tiny request. Needs OPENROUTER_API_KEY in .env and a model:
OPENROUTER_MODEL in .env, ``llm.model`` in config/thresholds.yaml, or
``--model`` to try one without editing either.

    .venv/bin/python eval/llm_smoke.py [--model <openrouter/model-id>]

Prints the reply, the model OpenRouter routed to, tokens and latency. The
call is also appended to eval/llm_calls.jsonl like every other call.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.adapters.llm import LLMClient, usage_by_stage  # noqa: E402

PROMPT = 'Reply with this JSON object and nothing else: {"ok": true, "service": "risk commentary"}'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="OpenRouter model id; overrides OPENROUTER_MODEL / llm.model")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    client = LLMClient.from_config(load_config())
    if args.model:
        client.model = args.model
    errors: list[str] = []
    r = client.call(PROMPT, stage="smoke", errors=errors)
    if r is None:
        print("FAILED:", *errors, sep="\n  ")
        return 1
    print(f"model:   {r.model}")
    print(f"content: {r.content!r}")
    print(f"parsed:  {r.parsed}")
    print(f"tokens:  {r.prompt_tokens} prompt / {r.completion_tokens} completion")
    print(f"latency: {r.latency_s:.2f}s over {r.attempts} attempt(s)")
    print(f"usage:   {usage_by_stage(client.records)}")
    return 0 if r.parsed is not None else 2


if __name__ == "__main__":
    sys.exit(main())
