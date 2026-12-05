"""Graph node functions (Design §4). Each returns a partial state update.

Like the routers, nodes that need config take it as a second argument;
``graph/build.py`` binds it with ``functools.partial``.
"""

from __future__ import annotations

from riskpilot.adapters.config_loader import RiskPilotConfig
from riskpilot.core import escalation
from riskpilot.core.anomaly import merge_anomalies
from riskpilot.core.returns import InsufficientHistoryError
from riskpilot.graph.routers import missing_holdings
from riskpilot.graph.state import RiskPilotState

__all__ = ["abort_run", "select_escalations"]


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
        "errors": [str(InsufficientHistoryError(missing, cfg.thresholds.min_observations, reasons))]
    }


def select_escalations(state: RiskPilotState, cfg: RiskPilotConfig) -> dict:
    """Rank eligible holdings and write ``escalations`` + ``escalated_tickers`` (§11.3).

    A node, not the edge: a conditional edge can't write state, and the
    writer prompt needs ``escalated_tickers``. ``escalation_router`` (T5.2)
    only reads what this writes.

    ``state["anomalies"]`` is the reducer's raw detector output, which is
    what `merge_anomalies` expects (it is not idempotent), so it is merged
    here. Recency counts back over the returns index, the data's own trading
    calendar.
    """
    esc = cfg.thresholds.escalation
    ranked = escalation.select_escalations(
        merge_anomalies(state.get("anomalies") or []),
        state.get("backtest") or {},
        state.get("iforest_scores"),
        cfg.portfolio_tickers,
        recent_since=escalation.recency_cutoff(state["returns"].index, esc.recency_window_days),
        iforest_percentile=esc.iforest_escalation_percentile,
        breach_excess_multiple=esc.breach_excess_multiple,
        max_investigations=esc.max_investigations,
    )
    return {"escalations": ranked, "escalated_tickers": [e.ticker for e in ranked]}
