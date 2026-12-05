"""The investigator log, ``eval/investigator_log.jsonl`` (Design §12.0 "Instrumentation").

One JSON line per finished investigation, written by the ``investigate``
wrapper on every path (concluded, capped, timed out, failed). The eval's
investigator metrics are reconstructed from this file: tool-call efficiency
(per-call ``changed_hypothesis``), the hypothesis distribution and the
inconclusive rate (§14.3).

Each line has the run's ``as_of``, the ``ticker``, ``priority`` and
``trigger``, the result (``hypothesis``, ``confidence``, ``reasoning``,
``n_iterations``, ``terminated_by``, ``model``), the full ``evidence_chain``
with each call's ``changed_hypothesis``, the ``hypothesis_trace``, the wall
time ``elapsed_s``, and ``logged_at``. Prompts and responses are not logged;
per-call latency and tokens are in ``eval/llm_calls.jsonl`` (§12.1).

Writing never raises: a log failure is a warning, not a failed run. The file
is gitignored.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riskpilot.models import InvestigationResult

__all__ = ["DEFAULT_LOG_PATH", "InvestigationLog", "investigation_record", "jsonable"]

logger = logging.getLogger(__name__)

DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "eval" / "investigator_log.jsonl"


def jsonable(x: Any) -> Any:
    """``x`` as plain JSON values: dataclasses, dates, numpy scalars, non-finite → None."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, (pd.Timestamp, dt.datetime, dt.date)):
        return x.isoformat()
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)


def investigation_record(
    payload: dict,
    result: InvestigationResult,
    *,
    hypothesis_trace: list | None = None,
    elapsed_s: float | None = None,
) -> dict:
    """The log line for one investigation, as JSON-ready values."""
    snapshot = payload.get("snapshot")
    return jsonable(
        {
            "as_of": getattr(snapshot, "as_of", None),
            "ticker": result.ticker,
            "priority": payload.get("priority"),
            "trigger": payload.get("trigger"),
            "hypothesis": result.hypothesis,
            "confidence": result.confidence,
            "reasoning": result.reasoning,
            "n_iterations": result.n_iterations,
            "terminated_by": result.terminated_by,
            "model": result.model,
            "evidence_chain": result.evidence_chain,
            "hypothesis_trace": hypothesis_trace or [],
            "elapsed_s": None if elapsed_s is None else round(elapsed_s, 3),
            "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
    )


class InvestigationLog:
    """Appends `investigation_record` lines to ``path``; safe across parallel branches."""

    def __init__(self, path: Path | str = DEFAULT_LOG_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()

    def __call__(
        self,
        payload: dict,
        result: InvestigationResult,
        *,
        hypothesis_trace: list | None = None,
        elapsed_s: float | None = None,
    ) -> None:
        try:
            record = investigation_record(
                payload, result, hypothesis_trace=hypothesis_trace, elapsed_s=elapsed_s
            )
            line = json.dumps(record, sort_keys=True)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception as e:  # logging must never fail an investigation
            logger.warning("could not write the investigator log %s: %s", self.path, e)
