"""One real call through the LLM adapter (Design §12.1, tasks T4.2, T4.4).

Costs one tiny request: on OpenRouter or Groq a free-tier request, on
claude-cli one message on your Claude subscription. The provider comes from
``.env`` (``LLM_PROVIDER``, or ``JUDGE_PROVIDER`` with ``--role judge``), or
from ``--provider`` to try one without editing it. The model is the
provider's model variable (``OPENROUTER_MODEL``, ``GROQ_MODEL``,
``CLAUDE_CLI_MODEL``; ``JUDGE_MODEL`` for the judge), or ``--model``.

    .venv/bin/python eval/llm_smoke.py [--provider claude-cli] [--model sonnet] [--role judge]

Prints the reply, the model the provider reports, tokens and latency. The
call is also appended to eval/llm_calls.jsonl like every other call.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskpilot.adapters import llm as llm_mod  # noqa: E402
from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.adapters.llm import LLMClient, usage_by_stage  # noqa: E402

PROMPT = 'Reply with this JSON object and nothing else: {"ok": true, "service": "risk commentary"}'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", choices=llm_mod.ROLES, default="pipeline", help="which .env settings to use")
    parser.add_argument("--provider", choices=sorted(llm_mod.PROVIDERS), help="overrides the role's provider")
    parser.add_argument("--model", help="overrides the role's model")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    cfg = load_config()
    client = LLMClient.from_config(cfg, role=args.role)
    if args.provider and args.provider != client.provider:
        # Re-resolve the key and model for the provider asked for.
        client.provider = args.provider
        client.api_key = llm_mod.load_api_key(provider=args.provider)
        client.model = llm_mod.load_model(cfg, provider=args.provider, role=args.role)
    if args.model:
        client.model = args.model
    if client.problem:
        print(f"Not configured: {client.problem}")
        return 1
    print(f"{args.role}: {client.describe()}")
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
