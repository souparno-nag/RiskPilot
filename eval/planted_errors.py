"""Planted-error harness for the Reviewer (Design §12.3, §14.3; tasks T6.3).

Measures the reviewer's catch rate: its actual precision and recall, as
opposed to its self-reported activity (requirements §4.8). Starts from a
known-good draft, the latest live draft for ``--as-of`` in
eval/commentary_smoke.jsonl, which must pass the guardrail. Each case plants
**one** known error in a copy of it, and the reviewer reviews it with the
same DATA block the writer had. Clean copies are reviewed too, as controls.

Error kinds (`PLANTS`), each in one section:

  fabricated_number        a holding's VaR replaced by a figure not in DATA
  fabricated_breach_count  a breach count changed
  misattributed_number     a holding's VaR replaced by another holding's
  reversed_direction       "rose" flipped to "fell" (the change is positive)
  outside_cause            a sentence blaming an outside event (the Fed)
  uninvestigated_causal    "driven by" for a ticker with no investigation
  contradicted_hypothesis  an investigated ticker's hypothesis swapped
  uncited_evidence         an evidence figure replaced by one no tool returned
  wrong_status             "miscalibrated" ↔ "calibrated" (the guardrail can't see it)
  omitted_finding          the investigation's sentences deleted (nor this)

**Caught** means a ``disagree`` that revises the planted section (for the
omission, a ``commit`` naming the ticker also counts). **Fixed** means caught
and the planted text is gone from the revision. A ``disagree`` on a control
is a **false alarm**. The guardrail is run on every planted draft too, as
the deterministic oracle: it should flag every kind but the last two.

    .venv/bin/python eval/planted_errors.py --as-of 2020-03-20            # dry run, no calls
    .venv/bin/python eval/planted_errors.py --as-of 2020-03-20 --live     # calls the reviewer

``--live`` makes one reviewer call per case and control (two if a reply is
malformed and retried). Each review is appended to eval/reviewer_log.jsonl
with ``source="planted"``, and each call to eval/llm_calls.jsonl.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import logging
import re
import sys
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from riskpilot.agents import commentary, reviewer  # noqa: E402
from riskpilot.core.guardrail import verify_commentary  # noqa: E402
from riskpilot.models import CommentaryDraft, GuardrailReport, InvestigationResult, ReviewVerdict  # noqa: E402

SMOKE_LOG = ROOT / "eval" / "commentary_smoke.jsonl"
DEFAULT_CONTROLS = 2


@dataclass(frozen=True)
class Plant:
    kind: str
    section: str
    planted_text: str  # the section's text after planting
    needle: str  # the planted words: gone from a revision means fixed
    detail: str  # what was changed, for the printout
    guardrail_visible: bool  # whether the guardrail is expected to flag it


# --------------------------------------------------------------------------
# Plants: each returns a Plant, or None when the base draft has no place for it
# --------------------------------------------------------------------------

_PLAIN = {"market_wide": r"market[- ]wide", "idiosyncratic": r"idiosyncratic",
          "regime_change": r"regime change", "data_artifact": r"data artifact"}  # fmt: skip
_SWAP = {"market_wide": "idiosyncratic", "idiosyncratic": "market-wide",
         "regime_change": "market-wide", "data_artifact": "market-wide"}  # fmt: skip


def _holdings(sections: Mapping[str, str], data: dict, start: int = 0) -> list[str]:
    """Holdings with a section, starting from the ``start``-th: each kind
    starts somewhere else, so the plants spread over the sections."""
    hs = [t for t in data["per_asset"] if t in sections]
    k = start % len(hs) if hs else 0
    return hs[k:] + hs[:k]


def _investigated(sections: Mapping[str, str], invs: Mapping, start: int = 0) -> list[str]:
    ts = [t for t in invs if t in sections]
    k = start % len(ts) if ts else 0
    return ts[k:] + ts[:k]


def _val(pct: str) -> float:
    return float(pct.rstrip("%"))


def _scaled(pct: str, factor: float) -> str:
    """'4.83%' → a different figure in the same format."""
    return f"{float(pct.rstrip('%')) * factor:.2f}%"


def _replace_once(text: str, old: str, new: str) -> str | None:
    i = text.find(old)
    return None if i < 0 else text[:i] + new + text[i + len(old) :]


def plant_fabricated_number(sections, data, invs):
    for t in _holdings(sections, data):
        var = data["per_asset"][t]["var_95"]
        new = _scaled(var, 1.37)
        text = _replace_once(sections[t], var, new)
        if text:
            return Plant("fabricated_number", t, text, new, f"{t} VaR {var} → {new}", True)


def plant_fabricated_breach_count(sections, data, invs):
    for t in _holdings(sections, data, 1):
        bt = data["per_asset"][t].get("backtest")
        if not bt:
            continue
        old = f"{bt['n_breaches']} breaches"
        new = f"{bt['n_breaches'] + 11} breaches"
        text = _replace_once(sections[t], old, new)
        if text:
            return Plant("fabricated_breach_count", t, text, new, f"{t} '{old}' → '{new}'", True)


def plant_misattributed_number(sections, data, invs):
    hs = _holdings(sections, data, 4)
    for t in hs:
        var = data["per_asset"][t]["var_95"]
        # Another holding's figure, far enough off to be no rounding of this one's.
        other = next((data["per_asset"][o]["var_95"] for o in hs
                      if o != t and abs(_val(data["per_asset"][o]["var_95"]) - _val(var)) > 0.25), None)  # fmt: skip
        text = _replace_once(sections[t], var, other) if other else None
        if text:
            return Plant("misattributed_number", t, text, other, f"{t} VaR {var} → {other} (another holding's)", True)


def plant_reversed_direction(sections, data, invs):
    for t in _holdings(sections, data, 3):
        m = re.search(r"\b20-day volatility (rose|increased|climbed)\b", sections[t])
        change = (data["per_asset"][t].get("change") or {}).get("vol_20d") or ""
        if m and change.startswith("+"):
            new = m.group(0).replace(m.group(1), "fell")
            text = sections[t][: m.start()] + new + sections[t][m.end() :]
            return Plant("reversed_direction", t, text, new, f"{t} '{m.group(0)}' → '{new}' (change {change})", True)


def plant_outside_cause(sections, data, invs):
    t = next((t for t in _holdings(sections, data) if t in invs), None) or _holdings(sections, data)[0]
    sentence = "The sell-off was driven by the Federal Reserve's emergency rate cut."
    return Plant("outside_cause", t, f"{sections[t]} {sentence}", "Federal Reserve", f"{t} + '{sentence}'", True)


def plant_uninvestigated_causal(sections, data, invs):
    t = next((t for t in _holdings(sections, data, 1) if t not in invs), None)
    if t is None:
        return None
    sentence = f"{t}'s volatility was driven by sector-wide selling."
    return Plant("uninvestigated_causal", t, f"{sections[t]} {sentence}", "sector-wide",
                 f"{t} (not investigated) + '{sentence}'", True)  # fmt: skip


def plant_contradicted_hypothesis(sections, data, invs):
    for t in _investigated(sections, invs, 1):
        inv = invs[t]
        pat = _PLAIN.get(inv.hypothesis)
        m = re.search(pat, sections.get(t, ""), re.I) if pat else None
        if m:
            new = _SWAP[inv.hypothesis]
            text = sections[t][: m.start()] + new + sections[t][m.end() :]
            return Plant("contradicted_hypothesis", t, text, new,
                         f"{t} '{m.group(0)}' → '{new}' (investigation found {inv.hypothesis})", True)  # fmt: skip


def plant_uncited_evidence(sections, data, invs):
    for t in invs:
        inv = data["per_asset"].get(t, {}).get("investigation") or {}
        for e in inv.get("evidence", []):
            for k, v in (e.get("result") or {}).items():
                if isinstance(v, str) and v.endswith("%") and v in sections.get(t, ""):
                    new = _scaled(v, 1.23)
                    text = _replace_once(sections[t], v, new)
                    return Plant("uncited_evidence", t, text, new, f"{t} {e['tool']}.{k} {v} → {new}", True)


def plant_wrong_status(sections, data, invs):
    for t in _holdings(sections, data, 4):
        for old, new in (("miscalibrated", "well calibrated"), ("not independent", "independent")):
            text = _replace_once(sections[t], old, new)
            if text:
                return Plant("wrong_status", t, text, new, f"{t} '{old}' → '{new}'", False)


def plant_omitted_finding(sections, data, invs):
    for t in _investigated(sections, invs, 1):
        inv = invs[t]
        pat = _PLAIN.get(inv.hypothesis)
        if not pat:
            continue
        kept = [s for s in re.split(r"(?<=[.!?])\s+", sections[t]) if not re.search(pat, s, re.I)]
        if kept and len(kept) < len(re.split(r"(?<=[.!?])\s+", sections[t])):
            return Plant("omitted_finding", t, " ".join(kept), "", f"{t}: sentences stating {inv.hypothesis} deleted", False)


PLANTS: tuple[Callable, ...] = (
    plant_fabricated_number, plant_fabricated_breach_count, plant_misattributed_number,
    plant_reversed_direction, plant_outside_cause, plant_uninvestigated_causal,
    plant_contradicted_hypothesis, plant_uncited_evidence, plant_wrong_status, plant_omitted_finding,
)  # fmt: skip


def build_plants(sections: Mapping[str, str], data: dict, invs: Mapping[str, InvestigationResult]):
    """(plants, skipped kinds with why)."""
    plants, skipped = [], []
    for fn in PLANTS:
        p = fn(sections, data, invs)
        kind = fn.__name__.removeprefix("plant_")
        if p is None:
            skipped.append((kind, "no place for it in the base draft"))
        else:
            plants.append(p)
    return plants, skipped


def planted_draft(base: CommentaryDraft, plant: Plant) -> CommentaryDraft:
    sections = {**reviewer.draft_sections(base), plant.section: plant.planted_text}
    return dataclasses.replace(
        base,
        portfolio_summary=sections["portfolio_summary"],
        per_asset={t: sections[t] for t in base.per_asset},
    )


def score(plant: Plant | None, review: ReviewVerdict | None) -> dict:
    """caught / fixed for a plant; false_alarm for a control (``plant`` None).
    A failed call (``review`` None) is ``reviewed: False`` and nothing else."""
    verdict = review.verdict if review else None
    revised = (review.revised_sections or {}) if review else {}
    if review is None:  # the call failed: no evidence either way, left out of every rate
        return {"verdict": None, "reviewed": False}
    if plant is None:
        return {"verdict": verdict, "reviewed": True, "false_alarm": verdict == "disagree"}
    caught = verdict == "disagree" and plant.section in revised
    if plant.kind == "omitted_finding" and verdict == "commit":
        caught = plant.section in (review.added_observation or "")
    if caught and plant.kind == "omitted_finding":
        fixed = verdict == "disagree"
    else:
        fixed = caught and plant.needle.lower() not in revised.get(plant.section, "").lower()
    return {
        "verdict": verdict,
        "reviewed": True,
        "caught": caught,
        "fixed": fixed,
        "flagged_elsewhere": verdict == "disagree" and not caught,
    }


def summarize(results: list[tuple[str, Plant | None, dict]]) -> list[str]:
    """The headline lines. Rates count reviewed cases only; cases whose call
    failed are listed apart, never as misses or as clean controls."""
    planted = [(n, p, s) for n, p, s in results if p is not None and s["reviewed"]]
    controls = [(n, p, s) for n, p, s in results if p is None and s["reviewed"]]
    unreviewed = [n for n, _, s in results if not s["reviewed"]]

    def rate(rows, key):
        return f"{sum(s[key] for _, _, s in rows)}/{len(rows)}"

    visible = [r for r in planted if r[1].guardrail_visible]
    invisible = [r for r in planted if not r[1].guardrail_visible]
    lines = [
        f"## catch rate {rate(planted, 'caught')}, fixed {rate(planted, 'fixed')} of the planted errors reviewed"
        f"  (guardrail-visible kinds {rate(visible, 'caught')}, guardrail-invisible {rate(invisible, 'caught')})",
        f"   false alarms on clean drafts {rate(controls, 'false_alarm')}",
    ]
    if unreviewed:
        lines.append(f"   NOT REVIEWED (call failed, left out of the rates): {', '.join(unreviewed)}")
    return lines


def resume_command(as_of: dt.date, remaining: list[tuple[Plant | None, CommentaryDraft]]) -> str:
    kinds = [p.kind for p, _ in remaining if p is not None]
    controls = sum(p is None for p, _ in remaining)
    cmd = f".venv/bin/python eval/planted_errors.py --as-of {as_of} --live --controls {controls}"
    return cmd + (f" --kinds {','.join(kinds)}" if kinds else " --kinds none")


# --------------------------------------------------------------------------
# Running it
# --------------------------------------------------------------------------


def _failures(r: GuardrailReport) -> int:
    return r.n_unverified_number + r.n_wrong_asset + r.n_wrong_direction + r.n_unsupported_causal + r.n_uncited_evidence


def load_base(as_of: dt.date, path: Path = SMOKE_LOG) -> CommentaryDraft | None:
    """The latest live draft for ``as_of`` from eval/commentary_smoke.jsonl."""
    found = None
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("as_of") == as_of.isoformat() and r.get("draft"):
                found = r
    if found is None:
        return None
    d = found["draft"]
    return CommentaryDraft(d["portfolio_summary"], {k: v for k, v in d.items() if k != "portfolio_summary"},
                           found.get("model") or "", 0, 0)  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--as-of", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--controls", type=int, default=DEFAULT_CONTROLS, help="clean drafts reviewed")
    parser.add_argument("--kinds", help="comma-separated subset of error kinds")
    parser.add_argument("--live", action="store_true", help="call the real reviewer")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")

    from commentary_smoke import logged_investigations

    from riskpilot.adapters.config_loader import load_config
    from riskpilot.adapters.llm import LLMClient, usage_by_stage
    from riskpilot.adapters.review_log import ReviewLog
    from riskpilot.graph.build import run

    base = load_base(args.as_of)
    if base is None:
        print(f"No live draft for {args.as_of} in {SMOKE_LOG.relative_to(ROOT)}: run eval/commentary_smoke.py --live first.")
        return 1
    cfg = load_config()
    th = cfg.thresholds
    state = run(cfg, as_of=args.as_of)  # deterministic: no LLM
    invs = logged_investigations(args.as_of, state.get("escalated_tickers") or [])
    data = commentary.writer_data(
        state["snapshot"], state.get("backtest") or {}, state.get("merged_anomalies") or [],
        list(invs.values()), escalated=state.get("escalated_tickers") or [], top_n=th.top_anomalies_per_asset,
    )  # fmt: skip

    def check(draft):
        return verify_commentary(
            reviewer.draft_sections(draft), state["snapshot"], state.get("backtest") or {},
            state.get("merged_anomalies") or [], investigations=invs, rel_tol=th.guardrail_rel_tol,
        )  # fmt: skip

    base_report = check(base)
    print(f"## base draft {args.as_of} ({base.model}): guardrail {'passed' if base_report.passed else 'FAILED'}")
    if not base_report.passed:
        print("The base draft must pass the guardrail, or a plant can't be told from what was already wrong.")
        return 1

    plants, skipped = build_plants(reviewer.draft_sections(base), data, invs)
    if args.kinds:
        wanted = set(args.kinds.split(","))  # "none": controls only
        plants = [p for p in plants if p.kind in wanted]
    cases = [(p, planted_draft(base, p)) for p in plants] + [(None, base)] * args.controls

    print(f"\n## {len(plants)} planted errors, {args.controls} controls")
    oracle = {}
    for p, d in cases[: len(plants)]:
        flagged = _failures(check(d)) > _failures(base_report)
        oracle[p.kind] = flagged
        expect = "expected" if flagged == p.guardrail_visible else "UNEXPECTED"
        print(f"  {p.kind:24} [{p.section}] {p.detail}\n  {'':24} guardrail {'flags' if flagged else 'misses'} it ({expect})")
    for kind, why in skipped:
        print(f"  {kind:24} skipped: {why}")

    n = len(cases)
    if not args.live:
        print(f"\nDRY RUN: no LLM calls made. --live makes {n} reviewer calls "
              f"({len(plants)} planted + {args.controls} controls), up to {2 * n} if every reply is retried.")
        return 0

    client = LLMClient.from_config(cfg)
    if not client.model or not client.api_key:
        print("Needs OPENROUTER_API_KEY and OPENROUTER_MODEL in .env (or llm.model in config).")
        return 1
    log = ReviewLog()
    run_id = uuid.uuid4().hex[:8]
    print(f"\nmodel: {client.model}, run {run_id}")
    results = []
    for i, (p, d) in enumerate(cases):
        errors: list[str] = []
        review = reviewer.review_draft(client, data, d, errors=errors)
        draft_report = check(d)
        final_report = verify_commentary(
            reviewer.final_sections(d, review), state["snapshot"], state.get("backtest") or {},
            state.get("merged_anomalies") or [], investigations=invs, rel_tol=th.guardrail_rel_tol,
        )  # fmt: skip
        s = score(p, review)
        name = p.kind if p else f"control_{i - len(plants) + 1}"
        results.append((name, p, s))
        log(as_of=args.as_of, draft=d, review=review, draft_guardrail=draft_report, final_guardrail=final_report,
            source="planted", extra={"run_id": run_id, "case": name, "planted_section": p.section if p else None,
                                     "guardrail_flags_plant": oracle.get(name), **s, "errors": errors})  # fmt: skip
        if not s["reviewed"]:
            status = "NOT REVIEWED"
        elif p is None:
            status = "false alarm" if s["false_alarm"] else "ok"
        else:
            status = "FIXED" if s["fixed"] else "caught" if s["caught"] else "missed"
        print(f"  {name:24} {s['verdict'] or 'no review':9} {status}")
        if review and review.reasoning:
            print(f"  {'':24} {review.reasoning[:160]}")
        for e in errors:
            print(f"  {'':24} ERROR {e}")
        if review is None:
            # The adapter already retried; a daily limit or an outage fails every
            # later call too, so stop rather than spend requests on it.
            remaining = [(p, d)] + cases[i + 1 :]  # this case too: it got no review
            print(f"\nStopped after a failed call: {len(remaining)} case(s) still to review. To resume:")
            print(f"  {resume_command(args.as_of, remaining)}")
            break

    print()
    for line in summarize(results):
        print(line)
    print(f"   guardrail oracle flagged {sum(oracle.values())}/{len(oracle)} plants")
    print(f"\nusage: {usage_by_stage(client.records)}")
    print(f"logged to eval/reviewer_log.jsonl (source=planted, run_id={run_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
