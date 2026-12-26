"""Deterministic conditional-edge functions (Design §11).

These are rule-based branches, not agentic judgment: no LLM call, no I/O, and
no state writes (a conditional edge can only choose where to go next). Each
takes the state plus the run's `RiskPilotConfig`; ``graph/build.py`` binds the
config with ``functools.partial`` so LangGraph sees a one-argument function.

The data-quality rules are deliberately not re-derived here:

- "missing" is `core.returns.short_holdings`, the same check
  `compute_returns` raises `InsufficientHistoryError` on, so the router and
  the returns step can never disagree about which holding is unusable;
- "stale" is `adapters.market_data.is_stale` with
  ``cache.max_data_lag_business_days``, the same rule and the same config
  value the cache uses.
"""

from __future__ import annotations

import logging
import math
from typing import Literal

from langgraph.types import Send

from riskpilot.adapters.config_loader import RiskPilotConfig
from riskpilot.adapters.market_data import is_stale
from riskpilot.agents.commentary import failure_lines
from riskpilot.agents.reviewer import ADDED_OBSERVATION
from riskpilot.core.returns import short_holdings
from riskpilot.graph.state import InvestigationState, RiskPilotState
from riskpilot.models import Escalation, MarketPanel

logger = logging.getLogger(__name__)

__all__ = [
    "FROZEN_FEED_DAYS",
    "DataQualityRoute",
    "AnomalyMethod",
    "missing_holdings",
    "frozen_holdings",
    "data_quality_router",
    "anomaly_method_router",
    "investigation_payload",
    "escalation_router",
    "correction_router",
]

FROZEN_FEED_DAYS = 5
"""A holding whose last this-many prices are identical is a frozen feed (§11.1)."""

DataQualityRoute = Literal["refetch", "proceed", "abort"]
AnomalyMethod = Literal["zscore", "both"]


# --------------------------------------------------------------------------
# data_quality_router (§11.1)
# --------------------------------------------------------------------------


def missing_holdings(panel: MarketPanel | None, cfg: RiskPilotConfig) -> dict[str, int]:
    """Holdings that are absent or below ``min_observations``, with their counts.

    `short_holdings` on the panel; with no panel at all, every holding is
    missing with 0 observations.
    """
    if panel is None:
        return {t: 0 for t in cfg.portfolio_tickers}
    return short_holdings(panel, cfg.thresholds.min_observations)


def frozen_holdings(panel: MarketPanel, days: int = FROZEN_FEED_DAYS) -> list[str]:
    """Holdings whose last ``days`` valid prices are all equal.

    Checks the *trailing* prices: a feed that has stopped updating repeats
    its last value, and that is what a refetch can fix. Context tickers are
    exempt, like every other data-quality trigger (requirements §4.1).
    """
    frozen = []
    for t in panel.portfolio_tickers:
        if t not in panel.adj_close.columns:
            continue  # absent holdings are `missing`, not frozen
        tail = panel.adj_close[t].dropna().iloc[-days:]
        if len(tail) == days and tail.nunique() == 1:
            frozen.append(t)
    return frozen


def data_quality_router(state: RiskPilotState, cfg: RiskPilotConfig) -> DataQualityRoute:
    """``"proceed"``, a single ``"refetch"``, or ``"abort"`` after the refetch.

    Only holdings are checked: a missing, stale or frozen context ticker
    never triggers a refetch or an abort. Staleness is measured from
    ``state["as_of"]``, never the clock, so a historical run with data
    through its ``as_of`` proceeds.

    Once ``refetch_count`` reaches 1 the only question left is whether any
    holding is still missing: if so ``"abort"`` (the run stops rather than
    renormalizing the weights, §16), otherwise ``"proceed"``, even if the
    data is still stale or frozen.
    """
    panel = state.get("panel")
    missing = missing_holdings(panel, cfg)

    if state.get("refetch_count", 0) >= 1:  # loop guard: one refetch only
        if missing:
            logger.warning("aborting: holdings still missing after refetch: %s", missing)
            return "abort"
        return "proceed"

    if panel is None or len(panel.adj_close) == 0:
        logger.info("refetch: empty panel")
        return "refetch"
    if missing:
        logger.info("refetch: missing holdings %s", missing)
        return "refetch"
    as_of = state.get("as_of") or panel.as_of  # the panel records the same requested date
    if is_stale(panel.last_data_date, as_of, cfg.thresholds.cache.max_data_lag_business_days):
        logger.info("refetch: last data %s is stale for as_of %s", panel.last_data_date, as_of)
        return "refetch"
    frozen = frozen_holdings(panel)
    if frozen:
        logger.info("refetch: frozen feed for %s", frozen)
        return "refetch"
    return "proceed"


# --------------------------------------------------------------------------
# anomaly_method_router (§11.2)
# --------------------------------------------------------------------------


def anomaly_method_router(state: RiskPilotState, cfg: RiskPilotConfig) -> AnomalyMethod:
    """``"both"`` (z-score + isolation forest) on fat tails or a miscalibrated VaR.

    Otherwise ``"zscore"``: z-score is valid on near-normal data, and a
    sample below ``min_observations`` is too small to fit a forest. There is
    no forest-only branch (§11.2). Only ``"miscalibrated"`` counts:
    ``"inconclusive"`` means the backtest couldn't tell, and routing on it
    would route on noise.
    """
    assets = state["snapshot"].per_asset.values()
    n = min(a.n_observations for a in assets)
    # A constant series has NaN kurtosis; it says nothing about fat tails.
    kurt = max(
        (a.excess_kurtosis for a in assets if math.isfinite(a.excess_kurtosis)),
        default=-math.inf,
    )
    miscal = any(r.status == "miscalibrated" for r in (state.get("backtest") or {}).values())

    if n < cfg.thresholds.min_observations:
        return "zscore"
    if kurt > cfg.thresholds.fat_tail_kurtosis or miscal:
        return "both"
    return "zscore"


# --------------------------------------------------------------------------
# escalation_router (§12.0 runtime fan-out)
# --------------------------------------------------------------------------


def investigation_payload(
    escalation: Escalation, state: RiskPilotState, cfg: RiskPilotConfig
) -> InvestigationState:
    """The ``Send`` payload that seeds one investigation (§9.1, §12.0).

    Carries every context key `diagnostics.call_tool` injects: ``panel``
    (prices and volume), ``returns`` (full universe), ``backtest``, the
    ticker's ``peers`` from ``peer_map`` and the ``benchmark``. Leaving any
    out makes the tools that need it unreachable. The frames are passed by
    reference, not copied: the subgraph only reads them.
    """
    inv = cfg.thresholds.investigator
    return {
        "ticker": escalation.ticker,
        "trigger": escalation.trigger,
        "priority": escalation.priority,
        "snapshot": state["snapshot"],
        "returns": state["returns"],  # FULL universe
        "panel": state["panel"],  # prices + volume
        "backtest": state["backtest"],
        "peers": list(inv.peer_map.get(escalation.ticker, ())),
        "benchmark": inv.benchmark_ticker,
        "run_deadline": state.get("run_deadline"),  # read by the investigate wrapper
        "evidence": [],
        "iteration": 0,
        "called_signatures": [],
        "hypothesis_trace": [],
    }


def escalation_router(state: RiskPilotState, cfg: RiskPilotConfig) -> list[Send] | str:
    """The edge after ``select_escalations``: one ``Send("investigate", ...)`` per escalation.

    N is known only at run time, up to ``max_investigations`` (already
    applied by the node). It only reads state: ``escalations`` and
    ``escalated_tickers`` are written by ``select_escalations``, so the
    tickers dispatched are exactly ``escalated_tickers``. With nothing
    escalated the run goes straight to ``write_commentary``.
    """
    escalated = state.get("escalations") or []
    if not escalated:
        return "write_commentary"
    return [Send("investigate", investigation_payload(e, state, cfg)) for e in escalated]


# --------------------------------------------------------------------------
# correction_router (§10.5 self-correction cycle, T6.4)
# --------------------------------------------------------------------------


def correction_router(state: RiskPilotState, cfg: RiskPilotConfig) -> str:
    """The edge after ``guardrail_check``: back to the writer, or the end.

    A failed check goes back to ``write_commentary`` (with the failed claims)
    while ``correction_attempts`` is below ``max_corrections``. A passed
    check, no check (no draft), or the cap reached ends the run; at the cap
    the final text renders with the guardrail's flags. Deterministic.

    It also ends, flagged, when the failures in the writer's sections repeat
    exactly what the last round was sent (``correction_failures``), so the
    writer didn't or couldn't fix them. "Only the reviewer's added
    observation failed" is an empty set of them: it gets one round, since the
    writer is sent the reviewer's point, and ends if it comes back empty.
    """
    report = state.get("guardrail")
    if report is None or report.passed:
        return "end"
    if state.get("correction_attempts", 0) >= cfg.thresholds.max_corrections:
        return "end"
    sections = {k: v for k, v in state["final_commentary"].items() if k != ADDED_OBSERVATION}
    failures = failure_lines(report, sections)
    previous = state.get("correction_failures")  # None before the first round
    if previous is not None and set(failures) == set(previous):
        logger.info("no further correction: the last round's failures repeated")
        return "end"
    return "write_commentary"
