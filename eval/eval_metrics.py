"""Eval metrics (design §14.3), computed from logged records. Pure: no I/O.

Inputs are plain dicts as the logs store them: investigator log lines
(`adapters/investigation_log.py`), reviewer log lines
(`adapters/review_log.py`), the eval's judge records and per-case
transcripts (`eval/run_eval.py`). Every rule here is pre-registered in
eval/README.md; this module only applies it.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

PATH_OF_SOURCE = {"anomaly_high": "a", "iforest_extreme": "b", "backtest_failure": "c"}
SCORED_PATHS = ("a", "b")
HYPOTHESES = ("idiosyncratic", "market_wide", "regime_change", "data_artifact", "inconclusive")


def _rate(n: int, d: int) -> float | None:
    return None if d == 0 else round(n / d, 4)


def _fraction(n: float, d: int) -> str:
    n_text = f"{n:g}" if isinstance(n, float) else str(n)
    return f"{n_text}/{d}"


# --------------------------------------------------------------------------
# Judge scores
# --------------------------------------------------------------------------


def case_scores(judge_records: Iterable[Mapping], pass_name: str = "main") -> dict[str, list[int]]:
    """``{case_id: [score, ...]}`` for one pass, in judging order."""
    out: dict[str, list[int]] = {}
    for r in judge_records:
        if r.get("pass") == pass_name and r.get("score") in (0, 1):
            out.setdefault(r["case_id"], []).append(int(r["score"]))
    return out


def judge_summary(cases: Sequence[Mapping], scores: Mapping[str, list[int]]) -> dict:
    """Headline (sum of per-case mean scores), by stratum, and inter-run variance.

    A case's score is the mean of its judge passes. ``majority`` counts cases
    with at least two of three passes at 1. Inter-run variance is the mean,
    over cases, of the population variance of their passes; ``unanimous`` is
    the share of cases whose passes all agree.
    """
    ids = [c["id"] for c in cases if c["id"] in scores]
    means = {i: sum(scores[i]) / len(scores[i]) for i in ids}
    total = sum(means.values())
    by_stratum: dict[str, dict] = {}
    for c in cases:
        if c["id"] not in means:
            continue
        s = by_stratum.setdefault(c["stratum"], {"score": 0.0, "n": 0})
        s["score"] += means[c["id"]]
        s["n"] += 1
    for s in by_stratum.values():
        s["score"] = round(s["score"], 3)
        s["text"] = f"{s['score']:g}/{s['n']}"
    variances = []
    for i in ids:
        v = scores[i]
        m = sum(v) / len(v)
        variances.append(sum((x - m) ** 2 for x in v) / len(v))
    unanimous = sum(len(set(scores[i])) == 1 for i in ids)
    return {
        "headline": {
            "score": round(total, 3),
            "n": len(ids),
            "text": f"{total:g}/{len(ids)}" + (f" ({total / len(ids):.2f})" if ids else ""),
            "majority": sum(sum(scores[i]) * 2 > len(scores[i]) for i in ids),
        },
        "by_stratum": by_stratum,
        "judge_inter_run_variance": {
            "mean_variance": round(sum(variances) / len(variances), 4) if variances else None,
            "unanimous": _fraction(unanimous, len(ids)),
            "flipped_cases": [i for i in ids if len(set(scores[i])) > 1],
        },
        "per_case": {i: {"scores": scores[i], "mean": round(means[i], 3)} for i in ids},
    }


def majority_verdicts(scores: Mapping[str, list[int]]) -> dict[str, int]:
    return {i: int(sum(v) * 2 > len(v)) for i, v in scores.items()}


def agreement(hand: Mapping[str, int | None], judge: Mapping[str, int]) -> dict:
    """Judge (majority of its passes) against the owner's blind hand scores."""
    pairs = [(c, h, judge.get(c)) for c, h in hand.items() if h in (0, 1) and c in judge]
    agree = sum(h == j for _, h, j in pairs)
    return {
        "agree": agree,
        "n": len(pairs),
        "text": _fraction(agree, len(pairs)),
        "disagreements": [{"case_id": c, "hand": h, "judge": j} for c, h, j in pairs if h != j],
        "pending": sorted(c for c, h in hand.items() if h not in (0, 1)),
    }


# --------------------------------------------------------------------------
# Reviewer
# --------------------------------------------------------------------------


def phi(xs: Sequence[bool], ys: Sequence[bool]) -> dict:
    """The φ coefficient of two binary series, with its 2×2 table."""
    a = sum(x and y for x, y in zip(xs, ys))
    b = sum(x and not y for x, y in zip(xs, ys))
    c = sum((not x) and y for x, y in zip(xs, ys))
    d = sum((not x) and (not y) for x, y in zip(xs, ys))
    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    return {
        "phi": None if denom == 0 else round((a * d - b * c) / denom, 4),
        "table": {"both": a, "reviewer_only": b, "guardrail_only": c, "neither": d},
        "n": a + b + c + d,
    }


def reviewer_metrics(review_lines: Sequence[Mapping]) -> dict:
    """Verdict base rates over every logged review (each correction round
    reviews a fresh draft), and the reviewer/guardrail correlation: did the
    reviewer disagree, against did the guardrail fail the writer's draft."""
    reviewed = [r for r in review_lines if r.get("verdict")]
    counts = Counter(r["verdict"] for r in reviewed)
    flagged = [r["verdict"] == "disagree" for r in reviewed if r.get("draft_guardrail")]
    failed = [not r["draft_guardrail"]["passed"] for r in reviewed if r.get("draft_guardrail")]
    return {
        "reviewer_base_rates": {v: _rate(counts.get(v, 0), len(reviewed)) for v in ("disagree", "commit", "affirm")},
        "reviewer_counts": {**{v: counts.get(v, 0) for v in ("disagree", "commit", "affirm")},
                            "inconclusive": sum(bool(r.get("inconclusive")) for r in reviewed),
                            "failed_calls": sum(not r.get("verdict") for r in review_lines),
                            "n": len(reviewed)},  # fmt: skip
        "reviewer_guardrail_correlation": phi(flagged, failed),
    }


def planted_catch_rate(review_lines: Iterable[Mapping]) -> dict | None:
    """The T6.3 planted-error harness result, from its reviewer-log lines
    (``source == "planted"``): the latest reviewed line per planted kind."""
    latest: dict[str, Mapping] = {}
    for r in review_lines:
        if r.get("source") == "planted" and r.get("reviewed", r.get("verdict") is not None):
            latest[r["case"]] = r
    if not latest:
        return None
    # A control (a clean draft) is a line the harness scored with
    # `false_alarm`; eval/planted_errors.py names them control_1, control_2...
    def is_control(k: str, r: Mapping) -> bool:
        return "false_alarm" in r or k.startswith(("control", "clean"))

    plants = {k: r for k, r in latest.items() if not is_control(k, r)}
    clean = {k: r for k, r in latest.items() if is_control(k, r)}
    caught = sum(bool(r.get("caught")) for r in plants.values())
    fixed = sum(bool(r.get("fixed")) for r in plants.values())
    false_alarms = sum(bool(r.get("false_alarm")) for r in clean.values())
    return {
        "caught": _fraction(caught, len(plants)),
        "fixed": _fraction(fixed, len(plants)),
        "false_alarms": _fraction(false_alarms, len(clean)),
        "models": sorted({str(r.get("model")) for r in latest.values()}),
        "run_ids": sorted({str(r.get("run_id")) for r in latest.values()}),
        "note": "from eval/planted_errors.py (T6.3), not rerun by this eval; see the models",
    }


# --------------------------------------------------------------------------
# Investigator
# --------------------------------------------------------------------------


def investigator_metrics(inv_lines: Sequence[Mapping], max_iterations: int) -> dict:
    calls = [c for r in inv_lines for c in r.get("evidence_chain") or []]
    seen = [c for c in calls if c.get("changed_hypothesis") is not None]
    moved = sum(bool(c["changed_hypothesis"]) for c in seen)
    hyp = Counter(r["hypothesis"] for r in inv_lines)
    term = Counter(r["terminated_by"] for r in inv_lines)
    iters = Counter(int(r.get("n_iterations", 0)) for r in inv_lines)
    n = len(inv_lines)
    return {
        "n_investigations": n,
        "tool_call_efficiency": _rate(moved, len(seen)),
        "tool_calls": {"total": len(calls), "seen_by_llm": len(seen), "moved_hypothesis": moved},
        "hypothesis_distribution": {h: _rate(hyp.get(h, 0), n) for h in HYPOTHESES},
        "inconclusive_rate": _rate(hyp.get("inconclusive", 0), n),
        "mean_iterations": round(sum(k * v for k, v in iters.items()) / n, 3) if n else None,
        "iteration_distribution": {str(k): iters.get(k, 0) for k in range(max_iterations + 1)},
        "terminated_by": dict(term),
        "terminated_by_cap_rate": _rate(term.get("iteration_cap", 0), n),
    }


def latest_by_ticker(inv_lines: Iterable[Mapping]) -> dict[str, Mapping]:
    out: dict[str, Mapping] = {}
    for r in inv_lines:
        out[r["ticker"]] = r
    return out


def known_answer_accuracy(
    cases: Sequence[Mapping],
    escalations: Mapping[str, Sequence[Mapping]],
    investigations: Mapping[str, Mapping[str, Mapping]],
) -> dict:
    """Hypothesis accuracy on known-answer cases, by eval/README.md "Scoring rules".

    ``escalations``: ``{case_id: [{"ticker", "source"}, ...]}`` from the run.
    ``investigations``: ``{case_id: {ticker: investigator log line}}``.
    Items escalated by path (a)/(b) and investigated are scored correct,
    wrong or inconclusive; path-(c) items and missed escalations are listed
    apart. Strict headline; market-wide and idiosyncratic split; lenient
    count with regime_change on a market-wide item at 0.5.
    """
    scored, unscored = [], []
    for case in cases:
        known = case.get("known_answer")
        if not known or case["id"] not in escalations:
            continue
        esc = {e["ticker"]: PATH_OF_SOURCE.get(e["source"], "?") for e in escalations[case["id"]]}
        invs = investigations.get(case["id"], {})
        answer = known["hypothesis"]
        if known["tickers"] == "any_escalated":
            tickers = list(esc)
            if not tickers:
                unscored.append({"case_id": case["id"], "ticker": None, "bucket": "not_escalated", "known": answer})
        else:
            tickers = list(known["tickers"])
        for t in tickers:
            item = {"case_id": case["id"], "ticker": t, "known": answer, "path": esc.get(t)}
            inv = invs.get(t)
            if inv is not None:
                item.update(hypothesis=inv["hypothesis"], terminated_by=inv["terminated_by"])
            if t not in esc:
                unscored.append({**item, "bucket": "not_escalated"})
            elif esc[t] not in SCORED_PATHS:
                unscored.append({**item, "bucket": "path_c"})
            elif inv is None:
                unscored.append({**item, "bucket": "not_investigated"})
            else:
                h = inv["hypothesis"]
                outcome = "correct" if h == answer else "inconclusive" if h == "inconclusive" else "wrong"
                scored.append({**item, "outcome": outcome})

    def tally(items: Sequence[Mapping]) -> dict:
        c = Counter(i["outcome"] for i in items)
        n = len(items)
        return {
            "correct": c.get("correct", 0),
            "wrong": c.get("wrong", 0),
            "inconclusive": c.get("inconclusive", 0),
            "n": n,
            "accuracy": _rate(c.get("correct", 0), n),
            "text": f"{c.get('correct', 0)}/{n} correct · {c.get('wrong', 0)} wrong · "
                    f"{c.get('inconclusive', 0)} inconclusive",  # fmt: skip
        }

    regime_mw = sum(i["known"] == "market_wide" and i.get("hypothesis") == "regime_change" for i in scored)
    correct = sum(i["outcome"] == "correct" for i in scored)
    return {
        "strict": tally(scored),
        "by_known_answer": {
            a: tally([i for i in scored if i["known"] == a]) for a in ("market_wide", "idiosyncratic")
        },
        "lenient": {
            "score": correct + 0.5 * regime_mw,
            "n": len(scored),
            "accuracy": _rate(correct + 0.5 * regime_mw, len(scored)),
            "regime_change_on_market_wide": regime_mw,
            "note": "secondary; never the headline (eval/README.md)",
        },
        "scored_items": scored,
        "unscored_items": unscored,
    }


# --------------------------------------------------------------------------
# Escalation and routing
# --------------------------------------------------------------------------


def escalation_metrics(escalations: Mapping[str, Sequence[Mapping]], n_cases: int) -> dict:
    by_path_tickers = Counter(PATH_OF_SOURCE.get(e["source"], "?") for es in escalations.values() for e in es)
    by_path_cases = Counter(
        p for es in escalations.values() for p in {PATH_OF_SOURCE.get(e["source"], "?") for e in es}
    )
    escalated = [c for c, es in escalations.items() if es]
    return {
        "cases_escalated": _fraction(len(escalated), n_cases),
        "n_cases_escalated": len(escalated),
        "done_when_min_5": len(escalated) >= 5,
        "escalated_tickers": sum(by_path_tickers.values()),
        "by_path_tickers": {p: by_path_tickers.get(p, 0) for p in ("a", "b", "c")},
        "by_path_cases": {p: by_path_cases.get(p, 0) for p in ("a", "b", "c")},
    }


def route(max_kurtosis: float | None, miscalibrated: bool, n_obs: int, threshold: float, min_obs: int) -> str:
    """`anomaly_method_router`'s rule (design §11.2) on recorded inputs."""
    if n_obs < min_obs:
        return "zscore"
    if (max_kurtosis is not None and max_kurtosis > threshold) or miscalibrated:
        return "both"
    return "zscore"


def router_split(inputs: Mapping[str, Mapping], threshold: float, min_obs: int) -> dict:
    """The branch split across cases; ``inputs[case_id]`` has max_kurtosis,
    miscalibrated, min_observations (and optionally the routed branch)."""
    branches = {c: route(v["max_kurtosis"], v["miscalibrated"], v["min_observations"], threshold, min_obs)
                for c, v in inputs.items()}  # fmt: skip
    n = len(branches)
    both = sum(b == "both" for b in branches.values())
    return {
        "threshold": threshold,
        "both": _fraction(both, n),
        "zscore": _fraction(n - both, n),
        "share_both": _rate(both, n),
        "discriminates": n > 0 and max(both, n - both) / n <= 0.85,
        "per_case": branches,
    }
