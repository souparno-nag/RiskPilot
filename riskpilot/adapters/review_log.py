"""The reviewer log, ``eval/reviewer_log.jsonl`` (Design §12.3 "Instrumentation").

One JSON line per review, written by the ``guardrail_check`` node once the
final text has been checked. The eval's reviewer metrics come from this file
(§14.3): verdict base rates, the reviewer/guardrail correlation, and the
commit-observation audit.

Each line has the run's ``as_of``, the ``verdict`` (``null`` when the
reviewer call failed), ``inconclusive``, ``reasoning``, the
``revised_sections`` keys and text, the ``added_observation``, the
``model``, a SHA-256 ``draft_hash`` of the draft's sections, and the
guardrail on both texts: ``draft_guardrail`` (the writer's draft, which the
reviewer can't change, so the correlation has an independent signal) and
``final_guardrail`` (the text that renders), each with ``passed`` and the
five failure counts. ``source`` says where the review came from
(``"graph"`` for a pipeline run).

Writing never raises: a log failure is a warning, not a failed run. The file
is gitignored.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any

from riskpilot.adapters.investigation_log import jsonable
from riskpilot.models import CommentaryDraft, GuardrailReport, ReviewVerdict

__all__ = ["DEFAULT_LOG_PATH", "ReviewLog", "draft_hash", "guardrail_summary", "review_record"]

logger = logging.getLogger(__name__)

DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "eval" / "reviewer_log.jsonl"


def draft_hash(sections: dict[str, str]) -> str:
    """SHA-256 of the sections as sorted-key JSON: equal drafts, equal hashes."""
    return hashlib.sha256(json.dumps(sections, sort_keys=True).encode("utf-8")).hexdigest()


def guardrail_summary(report: GuardrailReport | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "passed": report.passed,
        "n_verified": report.n_verified,
        "n_unverified_number": report.n_unverified_number,
        "n_wrong_asset": report.n_wrong_asset,
        "n_wrong_direction": report.n_wrong_direction,
        "n_unsupported_causal": report.n_unsupported_causal,
        "n_uncited_evidence": report.n_uncited_evidence,
    }


def review_record(
    *,
    as_of: Any,
    draft: CommentaryDraft,
    review: ReviewVerdict | None,
    draft_guardrail: GuardrailReport | None,
    final_guardrail: GuardrailReport | None,
    source: str = "graph",
    extra: dict | None = None,
) -> dict:
    """The log line for one review, as JSON-ready values."""
    sections = {"portfolio_summary": draft.portfolio_summary, **draft.per_asset}
    return jsonable(
        {
            "as_of": as_of,
            "source": source,
            "verdict": review.verdict if review else None,
            "inconclusive": review.inconclusive if review else None,
            "reasoning": review.reasoning if review else None,
            "revised_sections": review.revised_sections if review else None,
            "added_observation": review.added_observation if review else None,
            "model": review.model if review else None,
            "draft_model": draft.model,
            "draft_hash": draft_hash(sections),
            "draft_guardrail": guardrail_summary(draft_guardrail),
            "final_guardrail": guardrail_summary(final_guardrail),
            **(extra or {}),
            "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
    )


class ReviewLog:
    """Appends `review_record` lines to ``path``."""

    def __init__(self, path: Path | str = DEFAULT_LOG_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()

    def __call__(self, **kwargs) -> None:
        try:
            line = json.dumps(review_record(**kwargs), sort_keys=True)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception as e:  # logging must never fail a run
            logger.warning("could not write the reviewer log %s: %s", self.path, e)
