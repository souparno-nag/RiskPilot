"""Time whole pipeline runs, per stage, on the configured provider (Design §17.1, T7.1).

Runs the full graph (deterministic half, investigations, writer, reviewer,
guardrail, any correction rounds) for each ``--as-of`` date, one after
another, and prints when each stage finished, the per-stage LLM calls and
latency, and whether the run fits the whole-run budget from config
(``investigator.whole_run_budget_seconds``).

By default it is a DRY RUN: the deterministic half only (cached market data,
no LLM), showing what would be investigated. ``--live`` makes the LLM calls:
per date up to 3 investigations x 6 turns, the writer and reviewer, and up to
2 correction rounds of each. ``--no-budget`` lets a run go past the budget,
to measure how long it really takes; without it the run is cut where the
dashboard would cut it.

    .venv/bin/python eval/timed_run.py --as-of 2020-03-12 --as-of 2020-03-20
    LLM_PROVIDER=claude-cli .venv/bin/python eval/timed_run.py --as-of 2020-03-20 --live --no-budget

A live run logs to eval/investigator_log.jsonl, eval/reviewer_log.jsonl and
eval/llm_calls.jsonl, appends a summary line to eval/timed_runs.jsonl (all
gitignored), and saves a run with checked commentary to runs/ for the hosted
demo (``--no-store`` skips that).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskpilot.adapters import run_store  # noqa: E402
from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.adapters.investigation_log import InvestigationLog, jsonable  # noqa: E402
from riskpilot.adapters.llm import LLMClient, usage_by_stage  # noqa: E402
from riskpilot.adapters.review_log import ReviewLog  # noqa: E402
from riskpilot.graph import build, stream  # noqa: E402

TIMED_LOG = ROOT / "eval" / "timed_runs.jsonl"


def describe(event: stream.Event) -> str | None:
    """One progress line, or None for events not worth a line."""
    if event.kind == "node" and event.node != "investigate":
        return f"done {event.node}"
    if event.kind == "progress":
        e = event.data
        if e.get("stage") == "investigate":
            if e.get("done"):
                r = e["result"]
                return (f"investigation {e['ticker']}: {r.hypothesis} ({r.confidence}), {r.terminated_by}, "
                        f"{r.n_iterations} tools, {e.get('elapsed_s', 0):.1f} s")  # fmt: skip
            return f"investigating {e['ticker']}: {e['tools']} of {e['max_tools']} tools"
        if e.get("stage") == "write_commentary":
            return f"writer started{' (correction ' + str(e['attempt']) + ')' if e.get('attempt') else ''}"
        if e.get("stage") == "review_commentary":
            return "reviewer started"
    if event.kind == "error":
        return f"RUN FAILED: {event.data!r}"
    return None


def summary(handle: stream.RunHandle, records, budget: float) -> dict:
    state = handle.view
    timeline = handle.timeline
    det = next((t for t, n in timeline if n == "select_escalations"), None)
    invs = [t for t, n in timeline if n == "investigate"]
    total = handle.elapsed()
    return {
        "as_of": state.get("as_of"),
        "total_s": round(total, 1),
        "deterministic_s": None if det is None else round(det, 1),
        "investigations_done_s": round(max(invs), 1) if invs else None,
        "escalated": state.get("escalated_tickers") or [],
        "investigations": {
            r.ticker: [r.hypothesis, r.confidence, r.terminated_by, r.n_iterations]
            for r in state.get("investigations") or []
        },
        "correction_attempts": state.get("correction_attempts", 0),
        "guardrail_passed": None if state.get("guardrail") is None else state["guardrail"].passed,
        "budget_exhausted": state.get("budget_exhausted"),
        "budget_s": budget,
        "fits_budget": total <= budget,
        "usage": usage_by_stage(records),
        "timeline": [(round(t, 1), n) for t, n in timeline],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--as-of", type=dt.date.fromisoformat, action="append", required=True)
    parser.add_argument("--live", action="store_true", help="make the LLM calls")
    parser.add_argument("--no-budget", action="store_true", help="measure past the budget instead of cutting")
    parser.add_argument("--no-store", action="store_true", help="don't save the run to runs/")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")

    cfg = load_config()
    budget = build.budget_seconds(cfg)
    if not args.live:
        for as_of in args.as_of:
            state = build.run(cfg, as_of=as_of)
            esc = state.get("escalated_tickers") or []
            print(f"{as_of}: escalated {', '.join(esc) or 'none'} "
                  f"(live: up to {len(esc) * cfg.thresholds.investigator.max_iterations} investigator turns "
                  f"+ writer + reviewer, more on a correction)")  # fmt: skip
        print(f"\nDRY RUN: no LLM call made. Budget from config: {budget:g} s. --live makes the calls.")
        return 0

    rows = []
    for as_of in args.as_of:
        client = LLMClient.from_config(cfg)
        if client.problem:
            print(f"Not configured: {client.problem}")
            return 1
        print(f"\n## {as_of} on {client.describe()}, budget {'off' if args.no_budget else f'{budget:g} s'}")
        handle = stream.start_run(
            cfg,
            as_of=as_of,
            llm=client,
            investigation_log=InvestigationLog(),
            review_log=ReviewLog(),
            budget=None if args.no_budget else budget,
        )
        for event in handle.events():
            line = describe(event)
            if line:
                print(f"  {event.elapsed_s:6.1f} s  {line}")
        row = summary(handle, client.records, budget)
        row["provider"], row["model"] = client.provider, client.model
        rows.append(row)
        print(f"  total {row['total_s']} s (deterministic half {row['deterministic_s']} s); "
              f"{'fits' if row['fits_budget'] else 'OVER'} the {budget:g} s budget")  # fmt: skip
        for stage, u in row["usage"].items():
            print(f"  {stage}: {u}")
        with TIMED_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(jsonable(row)) + "\n")
        if not args.no_store and run_store.storable(handle.view):
            draft = handle.view.get("draft")
            stored = run_store.from_state(
                handle.view,
                provider=client.provider,
                model=(draft.model if draft else None) or client.model,
                timeline=handle.timeline,
                elapsed_s=handle.elapsed(),
                usage=row["usage"],
            )
            print(f"  saved {run_store.save(stored).relative_to(ROOT)}")

    print("\n## Summary")
    for r in rows:
        print(f"  {r['as_of']}: {r['total_s']} s, escalated {len(r['escalated'])}, "
              f"corrections {r['correction_attempts']}, guardrail {r['guardrail_passed']}, "
              f"{'fits' if r['fits_budget'] else 'OVER'} {budget:g} s")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
