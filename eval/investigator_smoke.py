"""Investigator smoke test on real data (Design §12.0, tasks T5.3).

Runs the full graph for one ``as_of`` on cached market data. By default it
is a DRY RUN: no LLM call, it only shows which tickers would be investigated
and the most LLM calls that could take. ``--live`` runs the investigators on
the real model (OPENROUTER_API_KEY and OPENROUTER_MODEL in .env) and prints
each evidence chain.

    .venv/bin/python eval/investigator_smoke.py --as-of 2020-03-20 --max-investigations 2
    .venv/bin/python eval/investigator_smoke.py --as-of 2020-03-20 --max-investigations 2 --live

Each live investigation makes at most ``max_iterations`` (6) calls. Every
investigation is appended to eval/investigator_log.jsonl, and every call to
eval/llm_calls.jsonl (both gitignored).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.adapters.investigation_log import InvestigationLog  # noqa: E402
from riskpilot.adapters.llm import LLMClient, usage_by_stage  # noqa: E402
from riskpilot.graph.build import run  # noqa: E402
from riskpilot.graph.subgraph import format_trigger  # noqa: E402


def with_investigator(cfg, *, max_investigations=None, timeout=None):
    th = cfg.thresholds
    esc = th.escalation
    inv = th.investigator
    if max_investigations is not None:
        esc = dataclasses.replace(esc, max_investigations=max_investigations)
    if timeout is not None:
        inv = dataclasses.replace(inv, timeout_seconds=timeout)
    return dataclasses.replace(cfg, thresholds=dataclasses.replace(th, escalation=esc, investigator=inv))


def print_escalations(state) -> None:
    escalations = state.get("escalations") or []
    print(f"## as_of {state.get('as_of')}: {len(escalations)} escalated")
    for e in escalations:
        print(f"\n{e.ticker} ({e.source}, priority {e.priority})")
        for line in format_trigger(e.trigger).splitlines():
            print(f"  {line}")


def print_investigation(r) -> None:
    print(f"\n### {r.ticker}: {r.hypothesis} ({r.confidence}), {r.terminated_by}, {r.n_iterations} tool calls")
    print(f"model: {r.model}")
    for i, c in enumerate(r.evidence_chain, 1):
        args = ", ".join(f"{k}={v}" for k, v in c.args.items())
        changed = {True: "changed hypothesis", False: "no change", None: "not read"}[c.changed_hypothesis]
        flag = f" ERROR {c.error}" if c.error else ""
        print(f"  [{i}] {c.tool}({args}){flag}  [{changed}]")
        print(f"      {c.result_summary}")
    print(f"reasoning: {r.reasoning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--as-of", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--max-investigations", type=int, help="cap escalations dispatched (config: 3)")
    parser.add_argument("--timeout", type=int, help="seconds per investigation (config: 60)")
    parser.add_argument("--live", action="store_true", help="call the real LLM (costs requests)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")

    cfg = with_investigator(
        load_config(), max_investigations=args.max_investigations, timeout=args.timeout
    )
    inv = cfg.thresholds.investigator

    if not args.live:
        state = run(cfg, as_of=args.as_of)
        print_escalations(state)
        n = len(state.get("escalations") or [])
        print(f"\nDRY RUN: no LLM calls made. --live would make at most {n * inv.max_iterations} "
              f"calls ({n} investigation(s) × {inv.max_iterations}), timeout {inv.timeout_seconds}s each.")
        return 0

    client = LLMClient.from_config(cfg)
    if not client.model or not client.api_key:
        print("Needs OPENROUTER_API_KEY and OPENROUTER_MODEL in .env (or llm.model in config).")
        return 1
    print(f"model: {client.model}, timeout {inv.timeout_seconds}s per investigation")
    state = run(cfg, as_of=args.as_of, llm=client, investigation_log=InvestigationLog())
    print_escalations(state)
    results = state.get("investigations") or []
    for r in results:
        print_investigation(r)
    for err in state.get("errors") or []:
        print(f"ERROR: {err}")

    chains = {r.ticker: [(c.tool, tuple(sorted(c.args.items()))) for c in r.evidence_chain] for r in results}
    tools = {t: [name for name, _ in chain] for t, chain in chains.items()}
    print("\n## Evidence chains")
    for t, names in tools.items():
        print(f"  {t}: {' → '.join(names) or '(none)'}")
    if len(results) >= 2:
        same_tools = len({tuple(v) for v in tools.values()}) == 1
        print(f"  tool sequences {'IDENTICAL' if same_tools else 'differ'} across tickers")
    print(f"\nusage: {usage_by_stage(client.records)}")
    print("logged to eval/investigator_log.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
