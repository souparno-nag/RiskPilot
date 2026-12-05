"""Graph node functions (Design §4). Each returns a partial state update.

Like the routers, nodes that need config take it as a second argument;
``graph/build.py`` binds it with ``functools.partial``.
"""

from __future__ import annotations

from riskpilot.adapters.config_loader import RiskPilotConfig
from riskpilot.core.returns import InsufficientHistoryError
from riskpilot.graph.routers import missing_holdings
from riskpilot.graph.state import RiskPilotState

__all__ = ["abort_run"]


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
