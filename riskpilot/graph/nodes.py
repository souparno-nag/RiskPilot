"""Graph node functions (Design §4). Each returns a partial state update.

Like the routers, nodes that need config take it as a keyword argument;
``graph/build.py`` binds it with ``functools.partial``. The two fetch nodes
also take ``fetch``, the market-data call, so the dashboard can put its
Streamlit cache in front of it and tests can serve fake prices.

Nodes read the run's parameters (holdings, weights, lookback) from ``cfg``.
The matching state inputs are written once from the same ``cfg``
(`graph.build.initial_state`), so they can't disagree.

Core functions are called through their modules (``risk.compute_snapshot``,
not a bare imported name), so a test that patches the module attribute
reaches the graph.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from riskpilot.adapters import market_data
from riskpilot.adapters.config_loader import RiskPilotConfig
from riskpilot.agents import commentary, reviewer
from riskpilot.core import guardrail as core_guardrail
from riskpilot.core import anomaly, backtest, context, escalation, risk
from riskpilot.core import returns as core_returns
from riskpilot.graph.routers import frozen_holdings, missing_holdings
from riskpilot.graph.state import InvestigationState, RiskPilotState
from riskpilot.graph.subgraph import budget_message, investigation_result, timeout_message
from riskpilot.models import InvestigationResult, MarketPanel

logger = logging.getLogger(__name__)

__all__ = [
    "BACKTEST_CONFIDENCE",
    "Fetch",
    "default_fetch",
    "assess_data_quality",
    "fetch_data",
    "refetch",
    "abort_run",
    "compute_risk",
    "backtest_var",
    "zscore",
    "iforest",
    "merge_anomalies",
    "select_escalations",
    "InvestigationLogger",
    "investigate",
    "unavailable_investigation",
    "write_commentary",
    "after_writer",
    "ReviewLogger",
    "review_commentary",
    "after_review",
    "guardrail_check",
    "Progress",
    "budget_spent",
]

Progress = Callable[[dict], None]
"""``progress(event)``: live progress for the dashboard (§17.1). Events are
plain dicts with a ``"stage"`` key; see `investigate`, `write_commentary`
and `review_commentary`. Must not raise; errors in it are logged and ignored."""


def _report(progress: Progress | None, **event: Any) -> None:
    if progress is None:
        return
    try:
        progress(event)
    except Exception:  # progress display must never fail a run
        logger.exception("progress callback failed")


def budget_spent(state: RiskPilotState, clock: Callable[[], float] = time.monotonic) -> bool:
    """Is the run's whole-run budget (``run_deadline``) spent? False without one."""
    deadline = state.get("run_deadline")
    return deadline is not None and clock() >= deadline

BACKTEST_CONFIDENCE = 0.95  # the backtest runs at 95% (§10.3, `BacktestResult.confidence`)

Fetch = Callable[..., MarketPanel]
"""``fetch(cfg, *, as_of, refresh) -> MarketPanel``, `market_data.fetch_panel`'s shape."""


def default_fetch(cfg: RiskPilotConfig, *, as_of, refresh: bool = False) -> MarketPanel:
    """`market_data.fetch_panel` with its default cache and downloader."""
    return market_data.fetch_panel(cfg, as_of=as_of, refresh=refresh)


# --------------------------------------------------------------------------
# Data stage
# --------------------------------------------------------------------------


def assess_data_quality(panel: MarketPanel, cfg: RiskPilotConfig) -> dict:
    """``state["data_quality"]``: the facts ``data_quality_router`` decides on.

    ``missing`` is every universe ticker without usable data, in universe
    order: the adapter's ``unavailable`` (plus context tickers that
    `compute_returns` dropped, once it has run) and any holding below
    ``min_observations``. ``stale`` and ``frozen`` cover holdings only.
    """
    short = missing_holdings(panel, cfg)
    missing = [t for t in panel.universe if t in panel.unavailable or t in short]
    return {
        "stale": market_data.is_stale(
            panel.last_data_date, panel.as_of, cfg.thresholds.cache.max_data_lag_business_days
        ),
        "missing": missing,
        "frozen": frozen_holdings(panel),
        "n_rows": len(panel.adj_close),
    }


def fetch_data(state: RiskPilotState, cfg: RiskPilotConfig, fetch: Fetch = default_fetch) -> dict:
    """Fetch the panel. ``as_of`` None resolves in the adapter (config, then today)."""
    panel = fetch(cfg, as_of=state.get("as_of"), refresh=False)
    return {
        "panel": panel,
        "as_of": panel.as_of,
        "refetch_count": 0,
        "data_quality": assess_data_quality(panel, cfg),
    }


def refetch(state: RiskPilotState, cfg: RiskPilotConfig, fetch: Fetch = default_fetch) -> dict:
    """The router's single refetch: bypasses the cache, counts toward the loop guard."""
    panel = fetch(cfg, as_of=state["as_of"], refresh=True)
    return {
        "panel": panel,
        "refetch_count": state.get("refetch_count", 0) + 1,
        "data_quality": assess_data_quality(panel, cfg),
    }


def abort_run(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    """Where ``data_quality_router``'s ``"abort"`` leads, just before END.

    Writes one error naming every missing or short holding, with its
    observation count and the adapter's ``unavailable`` reason. It is the
    same message `compute_returns` would raise, so the user sees one wording
    whichever check stops the run. Nothing else is written: the weights are
    never renormalized and no risk is computed.
    """
    panel = state.get("panel")
    missing = missing_holdings(panel, cfg)
    reasons = panel.unavailable if panel is not None else {}
    return {
        "errors": [
            str(
                core_returns.InsufficientHistoryError(
                    missing, cfg.thresholds.min_observations, reasons
                )
            )
        ]
    }


# --------------------------------------------------------------------------
# Compute stage
# --------------------------------------------------------------------------


def compute_risk(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    """Returns over the full universe, then the holdings-only `RiskSnapshot`.

    Reached only on ``"proceed"``, which ``data_quality_router`` gives only
    when `short_holdings` is empty: the same check `compute_returns` raises
    `InsufficientHistoryError` on. So that error can't occur here, and if it
    ever did it would be a bug worth a traceback.
    """
    result = core_returns.compute_returns(state["panel"], cfg.thresholds.min_observations)
    snapshot = risk.compute_snapshot(
        result.returns,
        {t: cfg.portfolio.weights[t] for t in cfg.portfolio_tickers},
        as_of=result.panel.as_of,
        lookback_days=cfg.portfolio.lookback_days,
        direction_lag_days=cfg.thresholds.direction_lag_days,
    )
    return {
        "panel": result.panel,  # minus context tickers dropped for short history
        "returns": result.returns,
        "snapshot": snapshot,
        "data_quality": assess_data_quality(result.panel, cfg),
    }


def backtest_var(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    th = cfg.thresholds
    return {
        "backtest": backtest.run_backtests(
            state["returns"],
            cfg.portfolio_tickers,
            window=th.backtest_window,
            lookback_days=cfg.portfolio.lookback_days,
            confidence=BACKTEST_CONFIDENCE,
            kupiec_alpha=th.kupiec_alpha,
            christoffersen_alpha=th.christoffersen_alpha,
            min_breaches_for_conclusive=th.min_breaches_for_conclusive,
            low_power_breach_threshold=th.low_power_breach_threshold,
        )
    }


# --------------------------------------------------------------------------
# Detection: zscore always, iforest alongside it on "both" (§11.2)
# --------------------------------------------------------------------------


def zscore(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    th = cfg.thresholds
    records = anomaly.detect_zscore(
        state["returns"],
        cfg.portfolio_tickers,
        lookback_days=cfg.portfolio.lookback_days,
        zscore_window=th.zscore_window,
        threshold=th.zscore_threshold,
    )
    return {"anomalies": records}  # the reducer: iforest may append in the same step


def iforest(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    th = cfg.thresholds
    scan = anomaly.detect_iforest(
        state["returns"],
        state["panel"].volume,
        cfg.portfolio_tickers,
        lookback_days=cfg.portfolio.lookback_days,
        zscore_window=th.zscore_window,
        contamination=th.iforest_contamination,
        random_state=th.iforest_random_state,
    )
    return {"anomalies": scan.records, "iforest_scores": scan.scores}


def merge_anomalies(state: RiskPilotState) -> dict:
    """Join the detector branches: label agreement, rank, record which method ran.

    ``anomalies`` is an ``operator.add`` reducer, so the merged list can't
    be written back into it. It goes to ``merged_anomalies`` instead, which
    every later reader uses (escalation, the writer, the dashboard). The raw
    list stays as the detectors' audit trail. ``anomaly_method`` is
    ``"both"`` exactly when the forest ran.
    """
    return {
        "merged_anomalies": anomaly.merge_anomalies(state.get("anomalies") or []),
        "anomaly_method": "both" if state.get("iforest_scores") is not None else "zscore",
    }


def select_escalations(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    """Rank eligible holdings and write ``escalations`` + ``escalated_tickers`` (§11.3).

    A node, not the edge: a conditional edge can't write state, and the
    writer prompt needs ``escalated_tickers``. ``escalation_router`` only
    reads what this writes. Reads ``merged_anomalies`` (agreement labels
    set). Recency counts back over the returns index, the data's own trading
    calendar.
    """
    esc = cfg.thresholds.escalation
    if "merged_anomalies" not in state:
        # A missing key is a wiring bug, not "no anomalies": treating it as
        # empty silently drops paths (a) and (b) and escalates on backtests only.
        raise KeyError("select_escalations needs state['merged_anomalies'] (merge node output)")
    ranked = escalation.select_escalations(
        state["merged_anomalies"],
        state.get("backtest") or {},
        state.get("iforest_scores"),
        cfg.portfolio_tickers,
        recent_since=escalation.recency_cutoff(state["returns"].index, esc.recency_window_days),
        iforest_percentile=esc.iforest_escalation_percentile,
        breach_excess_multiple=esc.breach_excess_multiple,
        max_investigations=esc.max_investigations,
    )
    return {"escalations": ranked, "escalated_tickers": [e.ticker for e in ranked]}


# --------------------------------------------------------------------------
# Investigation stage
# --------------------------------------------------------------------------


def unavailable_investigation(ticker: str, reason: str) -> InvestigationResult:
    """The result for an investigation that failed outright (§17)."""
    return InvestigationResult(
        ticker=ticker,
        hypothesis="inconclusive",
        confidence="low",
        evidence_chain=[],
        reasoning=f"Investigation unavailable: {reason}",
        n_iterations=0,
        terminated_by="error",
        model="",
    )


InvestigationLogger = Callable[..., None]
"""``log(payload, result, *, hypothesis_trace, elapsed_s)``, `InvestigationLog`'s shape."""


def investigate(
    payload: InvestigationState,
    cfg: RiskPilotConfig,
    investigator: Any,
    log: InvestigationLogger | None = None,
    clock: Callable[[], float] = time.monotonic,
    progress: Progress | None = None,
) -> dict:
    """Run one investigation and return ``{"investigations": [result]}``, nothing else.

    A wrapper around the compiled subgraph (``graph.subgraph``), not the
    subgraph itself. Added directly, the subgraph would write ``snapshot``,
    ``returns``, ``panel`` and ``backtest`` back to the parent from every
    branch. Those keys have no reducer, so two or more parallel branches
    raise ``InvalidUpdateError``. ``investigations`` has the ``operator.add``
    reducer, so the N ``Send`` branches merge.

    **Timeout** (``investigator.timeout_seconds``, §12.0 "Safety bounds").
    The subgraph gets a ``deadline``, after which it starts no LLM call. It
    runs in a daemon thread, and the wrapper stops waiting at the deadline
    too, for a call that hangs. Either way the result is
    ``terminated_by="error"`` and keeps the evidence gathered so far and the
    latest working hypothesis, as on the iteration cap. The abandoned thread
    ends at its next deadline check. The run's whole-run budget
    (``run_deadline`` in the payload, §17.1) caps the deadline too, with its
    own message.

    ``progress`` gets ``{"stage": "investigate", "ticker", "tools",
    "max_tools", "hypothesis", "confidence"}`` after each subgraph step and
    ``{..., "done": True, "result": result}`` at the end.

    A failure inside the subgraph, including hitting ``recursion_limit``,
    becomes a ``terminated_by="error"`` result for this ticker only: the
    other branches run on (§17). Every result, whatever the path, goes to
    ``log`` (``eval/investigator_log.jsonl`` in real runs).
    """
    ticker = payload["ticker"]
    inv = cfg.thresholds.investigator
    timeout = inv.timeout_seconds
    start = clock()
    deadline, reason = start + timeout, timeout_message(timeout)
    run_deadline = payload.get("run_deadline")
    if run_deadline is not None and run_deadline < deadline:
        deadline, reason = run_deadline, budget_message(inv.whole_run_budget_seconds, f"investigating {ticker}")
    run_state = {**payload, "deadline": deadline, "deadline_reason": reason}
    wait = max(deadline - start, 0.0)
    latest: dict[str, Any] = {"state": run_state}
    outcome: dict[str, Any] = {}
    done = threading.Event()

    def work() -> None:
        try:
            for state in investigator.stream(
                run_state,
                config={"recursion_limit": cfg.thresholds.investigator.recursion_limit},
                stream_mode="values",
            ):
                latest["state"] = state
                _report(
                    progress,
                    stage="investigate",
                    ticker=ticker,
                    tools=len(state.get("evidence") or []),
                    max_tools=inv.max_iterations,
                    hypothesis=state.get("working_hypothesis"),
                    confidence=state.get("working_confidence"),
                )
            outcome["final"] = latest["state"]
        except BaseException as e:  # reported by the waiting side
            outcome["error"] = e
        finally:
            done.set()

    threading.Thread(target=work, name=f"investigate-{ticker}", daemon=True).start()
    if not done.wait(wait):
        final = {**latest["state"], "error": reason, "timed_out": True}
        logger.warning("investigation of %s timed out after %.0fs", ticker, wait)
        result = investigation_result(final, cfg)
    elif "error" in outcome:
        e = outcome["error"]
        logger.error("investigation of %s failed", ticker, exc_info=e)
        final = latest["state"]
        result = unavailable_investigation(ticker, f"{type(e).__name__}: {e}")
    else:
        final = outcome["final"]
        result = final.get("result")
        if result is None:
            result = unavailable_investigation(ticker, "the investigator ended without a result")

    if log is not None:
        log(payload, result, hypothesis_trace=final.get("hypothesis_trace"), elapsed_s=clock() - start)
    _report(progress, stage="investigate", ticker=ticker, done=True, result=result, elapsed_s=clock() - start)
    return {"investigations": [result]}


# --------------------------------------------------------------------------
# Commentary stage
# --------------------------------------------------------------------------


def write_commentary(
    state: RiskPilotState,
    cfg: RiskPilotConfig,
    llm: Any,
    clock: Callable[[], float] = time.monotonic,
    progress: Progress | None = None,
) -> dict:
    """Draft the commentary (§12.2) from the run's results: ``{"draft", "errors"}``.

    Runs once after every investigation (or straight after
    ``select_escalations`` when nothing escalated), and again for each
    self-correction round (T6.4). The writer sees each investigation's
    hypothesis, confidence and evidence chain, never its ``reasoning``
    (`commentary.writer_data`). A failed first call leaves ``draft`` None
    with the reason in ``errors``: the numbers still render (§17).

    **Correction round.** A failed ``guardrail`` in state means
    ``correction_router`` sent the run back here. The node counts the round
    in ``correction_attempts`` and gives the writer its previous text (the
    final text that failed, reviewer revisions included) with every failed
    claim and the reason (`commentary.correction_from`). If that call fails,
    the node sets ``correction_failed`` and leaves ``draft``, ``review``,
    ``final_commentary`` and ``guardrail`` as they were, so the run ends on
    the last checked text, flagged, instead of losing it.

    **Budget** (§17.1). Past ``run_deadline`` no call is made: the node sets
    ``budget_exhausted`` and the run ends. Before a first draft that means no
    commentary; in a correction round the last checked text stands, flagged,
    as when a correction call fails.
    """
    th = cfg.thresholds
    report = state.get("guardrail")
    correcting = report is not None and not report.passed and bool(state.get("final_commentary"))
    if budget_spent(state, clock):
        stage = "the correction round" if correcting else "the commentary writer"
        msg = budget_message(th.investigator.whole_run_budget_seconds, stage)
        return {"budget_exhausted": msg, "errors": [msg]}
    _report(
        progress,
        stage="write_commentary",
        attempt=state.get("correction_attempts", 0) + 1 if correcting else 0,
    )
    correction = None
    update: dict[str, Any] = {}
    if correcting:
        attempt = state.get("correction_attempts", 0) + 1
        review = state.get("review")
        correction = commentary.correction_from(
            report,
            state["final_commentary"],
            list(state["snapshot"].per_asset),
            attempt=attempt,
            max_attempts=th.max_corrections,
            observation=review.added_observation if review and review.verdict == "commit" else None,
        )
        update["correction_attempts"] = attempt
        update["correction_failures"] = correction.failures
    errors: list[str] = []
    draft = commentary.write_commentary(
        llm,
        _writer_data(state, cfg),
        investigations=state.get("investigations") or [],
        direction_lag_days=th.direction_lag_days,
        errors=errors,
        correction=correction,
    )
    if correction is not None and draft is None:
        reason = f"correction {correction.attempt} produced no draft; the last checked text renders flagged"
        return {**update, "errors": [*errors, f"commentary: {reason}"], "correction_failed": reason}
    return {**update, "draft": draft, "errors": errors}


def after_writer(state: RiskPilotState) -> str:
    """The edge after ``write_commentary``: END if a correction round's
    writer call failed (the last checked text stands) or the run budget is
    spent, else the reviewer."""
    return "end" if state.get("correction_failed") or state.get("budget_exhausted") else "review_commentary"


def _writer_data(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    return commentary.writer_data(
        state["snapshot"],
        state.get("backtest") or {},
        state.get("merged_anomalies") or [],
        state.get("investigations") or [],
        escalated=state.get("escalated_tickers") or [],
        top_n=cfg.thresholds.top_anomalies_per_asset,
        recent_since=_recent_since(state, cfg),
        context=_context(state, cfg),
    )


def _context(state: RiskPilotState, cfg: RiskPilotConfig) -> dict | None:
    returns = state.get("returns")
    if returns is None or len(returns.index) == 0:
        return None
    return context.recent_context(
        returns,
        state["snapshot"],
        state.get("backtest") or {},
        benchmark=cfg.thresholds.investigator.benchmark_ticker,
        weights=state["snapshot"].portfolio.weights,
        lookback_days=state.get("lookback_days") or cfg.portfolio.lookback_days,
        recent_days=cfg.thresholds.escalation.recency_window_days,
    )


def _recent_falls(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    per_asset = (_context(state, cfg) or {}).get("per_asset", {})
    return {t: e["large_recent_fall"] for t, e in per_asset.items() if "large_recent_fall" in e}


def _recent_since(state: RiskPilotState, cfg: RiskPilotConfig):
    """The escalation recency cutoff (§11.3), so the writer's "recent" means
    the same days escalation does. None without returns (writer falls back)."""
    returns = state.get("returns")
    if returns is None or len(returns.index) == 0:
        return None
    return escalation.recency_cutoff(returns.index, cfg.thresholds.escalation.recency_window_days)


def review_commentary(
    state: RiskPilotState,
    cfg: RiskPilotConfig,
    llm: Any,
    clock: Callable[[], float] = time.monotonic,
    progress: Progress | None = None,
) -> dict:
    """Review the draft against the same DATA block (§12.3): ``{"review", "errors"}``.

    No draft (the writer failed), no review. A failed reviewer call leaves
    ``review`` None and the draft renders unchanged. Past ``run_deadline``
    no call is made: ``budget_exhausted`` is set and `after_review` ends the
    run, so an unreviewed, unchecked draft never becomes the final text.
    """
    draft = state.get("draft")
    if draft is None:
        return {"review": None}
    if budget_spent(state, clock):
        msg = budget_message(cfg.thresholds.investigator.whole_run_budget_seconds, "the reviewer")
        return {"budget_exhausted": msg, "errors": [msg]}
    _report(progress, stage="review_commentary")
    errors: list[str] = []
    review = reviewer.review_draft(llm, _writer_data(state, cfg), draft, errors=errors)
    return {"review": review, "errors": errors}


def after_review(state: RiskPilotState) -> str:
    """The edge after ``review_commentary``: END when the budget ran out
    there (the draft was never reviewed), else the guardrail."""
    return "end" if state.get("budget_exhausted") else "guardrail_check"


ReviewLogger = Callable[..., None]
"""``log(as_of=, draft=, review=, draft_guardrail=, final_guardrail=)``, `ReviewLog`'s shape."""


def guardrail_check(state: RiskPilotState, cfg: RiskPilotConfig, log: ReviewLogger | None = None) -> dict:
    """Checks 1-5 (§10.5) on the final text: ``{"final_commentary", "guardrail"}``.

    The final text is the draft with the reviewer's revisions or added
    observation (`reviewer.final_sections`); that is what renders, so that is
    what is checked. The draft is checked too, for ``log`` only
    (``eval/reviewer_log.jsonl`` in real runs): it is the signal the
    reviewer can't change, which the reviewer/guardrail correlation needs.
    No draft, nothing to check.
    """
    draft = state.get("draft")
    if draft is None:
        return {"final_commentary": None, "guardrail": None}
    review = state.get("review")
    final = reviewer.final_sections(draft, review)

    def check(sections):
        return core_guardrail.verify_commentary(
            sections,
            state["snapshot"],
            state.get("backtest") or {},
            state.get("merged_anomalies") or [],
            investigations=state.get("investigations") or [],
            rel_tol=cfg.thresholds.guardrail_rel_tol,
            recent_falls=_recent_falls(state, cfg),
        )

    report = check(final)
    if log is not None:
        draft_report = check(reviewer.draft_sections(draft)) if final != reviewer.draft_sections(draft) else report
        log(
            as_of=state.get("as_of"),
            draft=draft,
            review=review,
            draft_guardrail=draft_report,
            final_guardrail=report,
            extra={"correction_attempt": state.get("correction_attempts", 0)},
        )
    return {"final_commentary": final, "guardrail": report}
