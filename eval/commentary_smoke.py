"""Commentary Writer smoke test on real data (Design §12.2, tasks T6.1).

Runs the deterministic pipeline for one ``as_of`` (cached market data, no
LLM), then reuses the investigations already logged for that date in
eval/investigator_log.jsonl (the latest per escalated ticker), so the writer
can be tried without re-running the investigators. By default it is a DRY
RUN: it builds the writer's DATA block and prompt, shows what the writer
would see, and makes no LLM call. ``--live`` makes the writer call (1, or 2
if the reply is retried), prints the draft and checks it with the guardrail
(checks 1–5).

    .venv/bin/python eval/commentary_smoke.py --as-of 2020-03-20
    .venv/bin/python eval/commentary_smoke.py --as-of 2020-03-20 --show-prompt
    .venv/bin/python eval/commentary_smoke.py --as-of 2020-03-20 --live

Each live run is appended to eval/commentary_smoke.jsonl, and the call to
eval/llm_calls.jsonl (both gitignored). A live run also prints each
section's sentences, figures and words beside the previous logged draft for
the same date, if there is one, to compare prompt versions.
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

from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.adapters.investigation_log import DEFAULT_LOG_PATH, jsonable  # noqa: E402
from riskpilot.adapters.llm import LLMClient, usage_by_stage  # noqa: E402
from riskpilot.agents import commentary  # noqa: E402
from riskpilot.core.guardrail import figures, split_sentences, verify_commentary  # noqa: E402
from riskpilot.graph.build import run  # noqa: E402
from riskpilot.models import InvestigationResult, ToolCall  # noqa: E402

SMOKE_LOG = ROOT / "eval" / "commentary_smoke.jsonl"


def logged_investigations(as_of: dt.date, tickers, path: Path = DEFAULT_LOG_PATH) -> dict[str, InvestigationResult]:
    """The latest logged investigation per ticker for ``as_of``, rebuilt as results."""
    found: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("as_of") == as_of.isoformat() and r.get("ticker") in tickers:
                found[r["ticker"]] = r  # later lines win
    return {
        t: InvestigationResult(
            ticker=t,
            hypothesis=r["hypothesis"],
            confidence=r["confidence"],
            evidence_chain=[
                ToolCall(
                    tool=c["tool"],
                    args=c["args"],
                    result_summary=c.get("result_summary") or "",
                    result_values=c.get("result_values") or {},
                    changed_hypothesis=c.get("changed_hypothesis"),
                    error=c.get("error"),
                )
                for c in r.get("evidence_chain") or []
            ],
            reasoning=r.get("reasoning") or "",
            n_iterations=r.get("n_iterations", 0),
            terminated_by=r["terminated_by"],
            model=r.get("model") or "",
        )
        for t, r in found.items()
    }


def previous_draft(as_of: dt.date, path: Path = SMOKE_LOG) -> dict | None:
    """The latest logged live run for ``as_of``: its draft, model and time."""
    found = None
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("as_of") == as_of.isoformat() and r.get("draft"):
                found = r
    return found


def shape(text: str) -> str:
    return f"{len(split_sentences(text))} sent, {len(figures(text)):>2} fig, {len(text.split()):>3} words"


def compare(sections: dict[str, str], previous: dict | None) -> list[str]:
    """One line per section: this draft's shape, and the previous draft's."""
    if previous is None:
        return [f"  {k:<18} {shape(v)}" for k, v in sections.items()]
    old = previous["draft"]
    lines = [f"  {'section':<18} {'this draft':<28} previous ({previous.get('model')}, {previous.get('logged_at')})"]
    for k, v in sections.items():
        lines.append(f"  {k:<18} {shape(v):<28} {shape(old[k]) if k in old else '-'}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--as-of", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--no-investigations", action="store_true", help="write as if none ran")
    parser.add_argument("--show-prompt", action="store_true", help="print the full writer prompt")
    parser.add_argument("--live", action="store_true", help="call the real LLM (1-2 requests)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")

    cfg = load_config()
    th = cfg.thresholds
    state = run(cfg, as_of=args.as_of)  # deterministic: no LLM
    if state.get("snapshot") is None:
        print("the deterministic run stopped early:", *(state.get("errors") or []), sep="\n  ")
        return 1
    escalated = state.get("escalated_tickers") or []
    invs = {} if args.no_investigations else logged_investigations(args.as_of, escalated)
    data = commentary.writer_data(
        state["snapshot"],
        state.get("backtest") or {},
        state.get("merged_anomalies") or [],
        list(invs.values()),
        escalated=escalated,
        top_n=th.top_anomalies_per_asset,
    )
    prompt = commentary.render_prompt(data, direction_lag_days=th.direction_lag_days)

    print(f"## as_of {args.as_of}: escalated {', '.join(escalated) or 'none'}")
    for t in escalated:
        r = invs.get(t)
        if r is None:
            print(f"  {t}: no logged investigation for this date (the writer sees it as escalated only)")
        else:
            tools = " → ".join(c.tool for c in r.evidence_chain) or "(no evidence)"
            print(f"  {t}: {r.hypothesis} ({r.confidence}), {r.terminated_by}; {tools}")
    data_text = json.dumps(data)  # the DATA block only: the rules name pandemics on purpose
    leaked = [t for t, r in invs.items() if r.reasoning and r.reasoning[:60] in data_text]
    outside = [w for w in ("COVID", "covid", "pandemic", "reasoning") if w in data_text]
    print(f"prompt: {len(prompt):,} characters; investigator reasoning in prompt: "
          f"{'YES ' + ', '.join(leaked) if leaked else 'no'}; outside words in DATA: {outside or 'none'}")
    if args.show_prompt:
        print("\n" + prompt)

    if not args.live:
        print("\nDRY RUN: no LLM call made. --live makes 1 writer call (2 if the reply is retried).")
        return 0

    client = LLMClient.from_config(cfg)
    if client.problem:
        print(f"Not configured: {client.problem}")
        return 1
    print(f"\nmodel: {client.describe()}")
    previous = previous_draft(args.as_of)
    errors: list[str] = []
    draft = commentary.write_commentary(
        client, data, investigations=invs, direction_lag_days=th.direction_lag_days, errors=errors
    )
    for err in errors:
        print(f"ERROR: {err}")
    if draft is None:
        print("no draft")
        return 1

    sections = {"portfolio_summary": draft.portfolio_summary, **draft.per_asset}
    print("\n## Draft")
    for key, text in sections.items():
        print(f"\n[{key}]\n{text}")

    report = verify_commentary(
        sections,
        state["snapshot"],
        state.get("backtest") or {},
        state.get("merged_anomalies") or [],
        investigations=invs,
        rel_tol=th.guardrail_rel_tol,
    )
    failed = [c for c in report.claims if c.status != "verified"]
    print(
        f"\n## Guardrail: {'PASSED' if report.passed else 'FAILED'}, {report.n_verified} verified; "
        f"unverified {report.n_unverified_number}, wrong asset {report.n_wrong_asset}, "
        f"wrong direction {report.n_wrong_direction}, unsupported causal {report.n_unsupported_causal}, "
        f"uncited evidence {report.n_uncited_evidence}"
    )
    for c in failed:
        value = "" if c.parsed_value is None else f" {c.parsed_value:g}"
        print(f"  {c.status} [{c.asset or 'portfolio'}]{value}: {c.note or c.metric or ''}\n    \"{c.sentence}\"")
    print(f"\n## Shape (limits: {commentary.MAX_SENTENCES} sentences, {commentary.MAX_FIGURES} figures a section)")
    print(*compare(sections, previous), sep="\n")
    print(f"\nusage: {usage_by_stage(client.records)}")

    record = {
        "as_of": args.as_of,
        "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": draft.model,
        "investigations": {t: [r.hypothesis, r.confidence, r.terminated_by] for t, r in invs.items()},
        "draft": sections,
        "errors": errors,
        "guardrail": {k: v for k, v in jsonable(report).items() if k != "claims"},
        "failed_claims": failed,
        "usage": usage_by_stage(client.records),
    }
    with SMOKE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(jsonable(record)) + "\n")
    print(f"logged to {SMOKE_LOG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
