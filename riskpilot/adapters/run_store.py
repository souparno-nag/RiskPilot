"""Stored runs: the LLM half of a run, saved for the hosted demo (Design §13).

The hosted dashboard (``RISKPILOT_HOSTED=1``) makes no LLM call. It computes
the metrics live and shows the commentary and investigations of the most
recent stored run. A local run with an LLM saves that half here once its
commentary has been checked (`storable`): one JSON file per run in
``runs/`` at the repo root, named ``<as_of>_<run_at>.json``. Unlike the
``eval/*.jsonl`` logs these files are not gitignored, because the hosted
deployment can only read what is committed: commit the run you want shown.

A stored run keeps what the panels draw: the escalated tickers, each
`InvestigationResult` (evidence chain and reasoning included), the draft,
the review, the final text and its `GuardrailReport`, the correction count,
any budget or correction notice, the run's errors, the provider and model
(the page must name them: the stored text was not written by the hosted
model), the per-node timeline and the per-stage LLM usage.

`latest` prefers the newest run for the requested ``as_of`` and falls back
to the newest run of any date; the page says which date the text describes.
Reading never raises: an unreadable file is skipped with a warning.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from riskpilot.adapters.investigation_log import jsonable
from riskpilot.models import (
    Claim,
    CommentaryDraft,
    GuardrailReport,
    InvestigationResult,
    ReviewVerdict,
    ToolCall,
)

__all__ = ["DEFAULT_RUNS_DIR", "StoredRun", "from_state", "latest", "load", "save", "storable"]

logger = logging.getLogger(__name__)

DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


@dataclass(frozen=True)
class StoredRun:
    as_of: dt.date
    run_at: dt.datetime  # UTC, when the run finished
    provider: str
    model: str | None
    escalated_tickers: list[str]
    investigations: list[InvestigationResult]
    draft: CommentaryDraft | None
    review: ReviewVerdict | None
    final_commentary: dict[str, str] | None
    guardrail: GuardrailReport | None
    correction_attempts: int = 0
    correction_failed: str | None = None
    budget_exhausted: str | None = None
    errors: list[str] = field(default_factory=list)
    timeline: list[tuple[float, str]] = field(default_factory=list)  # (seconds, node)
    elapsed_s: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)  # llm.usage_by_stage
    path: Path | None = None  # where it was read from or written to


def storable(state: dict) -> bool:
    """Worth storing: the commentary exists and was checked by the guardrail."""
    return bool(state.get("final_commentary")) and state.get("guardrail") is not None


def from_state(
    state: dict,
    *,
    provider: str,
    model: str | None,
    timeline=(),
    elapsed_s: float | None = None,
    usage: dict | None = None,
    run_at: dt.datetime | None = None,
) -> StoredRun:
    """The stored part of a final `RiskPilotState`."""
    return StoredRun(
        as_of=state["as_of"],
        run_at=run_at or dt.datetime.now(dt.timezone.utc),
        provider=provider,
        model=model,
        escalated_tickers=list(state.get("escalated_tickers") or []),
        investigations=list(state.get("investigations") or []),
        draft=state.get("draft"),
        review=state.get("review"),
        final_commentary=state.get("final_commentary"),
        guardrail=state.get("guardrail"),
        correction_attempts=state.get("correction_attempts", 0),
        correction_failed=state.get("correction_failed"),
        budget_exhausted=state.get("budget_exhausted"),
        errors=list(state.get("errors") or []),
        timeline=[(float(t), str(n)) for t, n in timeline],
        elapsed_s=elapsed_s,
        usage=dict(usage or {}),
    )


def save(run: StoredRun, runs_dir: Path | str | None = None) -> Path:
    """Write ``run`` as JSON; returns the file's path."""
    runs_dir = Path(runs_dir or DEFAULT_RUNS_DIR)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{run.as_of.isoformat()}_{run.run_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    record = jsonable(run)
    record.pop("path", None)
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def _tool_call(d: dict) -> ToolCall:
    return ToolCall(
        tool=d["tool"],
        args=d.get("args") or {},
        result_summary=d.get("result_summary") or "",
        result_values=d.get("result_values") or {},
        changed_hypothesis=d.get("changed_hypothesis"),
        error=d.get("error"),
    )


def _investigation(d: dict) -> InvestigationResult:
    return InvestigationResult(
        ticker=d["ticker"],
        hypothesis=d["hypothesis"],
        confidence=d["confidence"],
        evidence_chain=[_tool_call(c) for c in d.get("evidence_chain") or []],
        reasoning=d.get("reasoning") or "",
        n_iterations=d.get("n_iterations", 0),
        terminated_by=d["terminated_by"],
        model=d.get("model") or "",
    )


def _optional(builder, d):
    return None if d is None else builder(d)


def _guardrail(d: dict) -> GuardrailReport:
    return GuardrailReport(**{**d, "claims": [Claim(**c) for c in d.get("claims") or []]})


def load(path: Path | str) -> StoredRun:
    """Read one stored run. Raises on a malformed file (`latest` skips those)."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    return StoredRun(
        as_of=dt.date.fromisoformat(d["as_of"]),
        run_at=dt.datetime.fromisoformat(d["run_at"]),
        provider=d["provider"],
        model=d.get("model"),
        escalated_tickers=list(d.get("escalated_tickers") or []),
        investigations=[_investigation(i) for i in d.get("investigations") or []],
        draft=_optional(lambda x: CommentaryDraft(**x), d.get("draft")),
        review=_optional(lambda x: ReviewVerdict(**x), d.get("review")),
        final_commentary=d.get("final_commentary"),
        guardrail=_optional(_guardrail, d.get("guardrail")),
        correction_attempts=d.get("correction_attempts", 0),
        correction_failed=d.get("correction_failed"),
        budget_exhausted=d.get("budget_exhausted"),
        errors=list(d.get("errors") or []),
        timeline=[(float(t), str(n)) for t, n in d.get("timeline") or []],
        elapsed_s=d.get("elapsed_s"),
        usage=d.get("usage") or {},
        path=path,
    )


def latest(as_of: dt.date | None = None, runs_dir: Path | str | None = None) -> StoredRun | None:
    """The newest stored run for ``as_of``, else the newest of any date, else None."""
    runs_dir = Path(runs_dir or DEFAULT_RUNS_DIR)
    runs = []
    for path in sorted(runs_dir.glob("*.json")) if runs_dir.is_dir() else []:
        try:
            runs.append(load(path))
        except Exception as e:  # a bad file must not take the page down
            logger.warning("skipping unreadable stored run %s: %s", path, e)
    if not runs:
        return None
    same_day = [r for r in runs if r.as_of == as_of]
    return max(same_day or runs, key=lambda r: r.run_at)
