"""Main graph assembly (Design §4).

    START → fetch_data ─data_quality_router─┬─ proceed → compute_risk
                 ▲                           ├─ refetch → refetch ─┐ (once)
                 └───────────────────────────┼─────────────────────┘
                                             └─ abort → abort_run → END
    compute_risk → backtest_var ─anomaly_method_router─┬─ zscore
                                                       └─ zscore ∥ iforest
    → merge_anomalies → select_escalations ─escalation_router─┬─ none ──────────────────┐
                                                              └─ Send ×N → investigate ─┴→ write_commentary
    → review_commentary ─after_review→ guardrail_check ─correction_router─┬─ passed / cap / no fix → END
           ▲                                                             └─ failed → write_commentary (again)
           └─ (after_writer: a failed correction call → END)
    after_writer / after_review also end the run once the whole-run budget
    (``run_deadline``, §17.1) is spent: no LLM stage starts past it.

``investigate`` (one per escalated ticker, in parallel) and the commentary
stages (once, after all of them) run only when `build_graph` is given an
``llm``. Without one the run ends after ``select_escalations`` with
``escalations`` written and no investigations, so nothing here makes a paid
call unless asked to. ``guardrail_check`` checks the final text (draft plus
the reviewer's changes). On a failure ``correction_router`` sends the run
back to the writer with the failed claims, at most ``max_corrections`` (2)
times; after that, or once another round couldn't change anything, the text
renders flagged (§10.5, T6.4).

Headless run (real data through yfinance and the parquet cache)::

    python -m riskpilot.graph.build                    # live: as_of from config, else today
    python -m riskpilot.graph.build --as-of 2020-03-20
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
from collections import Counter
from collections.abc import Callable
from functools import partial

import pandas as pd
from langgraph.graph import END, START, StateGraph

from riskpilot.adapters.config_loader import RiskPilotConfig, load_config
from riskpilot.core import risk
from riskpilot.graph import nodes
from riskpilot.graph.routers import (
    anomaly_method_router,
    data_quality_router,
    correction_router,
    escalation_router,
)
from riskpilot.graph.state import RiskPilotState
from riskpilot.graph.subgraph import LLM, build_investigator

__all__ = ["budget_seconds", "build_graph", "initial_state", "run", "format_result", "main"]

_DATA_QUALITY_PATHS = {"refetch": "refetch", "proceed": "compute_risk", "abort": "abort_run"}


def _detectors(state: RiskPilotState, cfg: RiskPilotConfig) -> list[str]:
    """``anomaly_method_router``'s verdict as the detector nodes to run (in parallel)."""
    if anomaly_method_router(state, cfg) == "both":
        return ["zscore", "iforest"]
    return ["zscore"]


def _end(state: RiskPilotState) -> str:
    return END


def build_graph(
    cfg: RiskPilotConfig,
    *,
    fetch: nodes.Fetch = nodes.default_fetch,
    llm: LLM | None = None,
    investigation_log: nodes.InvestigationLogger | None = None,
    review_log: nodes.ReviewLogger | None = None,
    clock: Callable[[], float] = time.monotonic,
    progress: nodes.Progress | None = None,
    investigate: bool = True,
):
    """The compiled main graph for ``cfg``.

    ``fetch`` is the market-data call (`market_data.fetch_panel`'s shape):
    the dashboard passes its Streamlit-cached fetch, tests a fake one.
    ``llm`` drives the investigators (`LLMClient` or a test fake); ``None``
    skips the investigation stage. ``investigation_log`` receives every
    finished investigation: real runs pass an `InvestigationLog`, which
    appends to ``eval/investigator_log.jsonl``. ``review_log`` likewise gets
    every review (`ReviewLog`, ``eval/reviewer_log.jsonl``). ``clock``
    reads ``run_deadline`` and the investigation deadlines (it must be the
    clock that set them); ``progress`` gets the LLM stages' live events
    (`nodes.Progress`). ``investigate=False`` is the eval's ablation
    (§14.3): escalations are still selected and reach the writer as
    ESCALATED, but no investigator runs.
    Raises ``ValueError`` here, before any fetch, if the VaR levels or vol
    windows in config don't match the `AssetRisk` fields.
    """
    risk.check_metric_config(cfg.thresholds.var_confidence, cfg.thresholds.vol_windows)

    g = StateGraph(RiskPilotState)
    g.add_node("fetch_data", partial(nodes.fetch_data, cfg=cfg, fetch=fetch))
    g.add_node("refetch", partial(nodes.refetch, cfg=cfg, fetch=fetch))
    g.add_node("abort_run", partial(nodes.abort_run, cfg=cfg))
    g.add_node("compute_risk", partial(nodes.compute_risk, cfg=cfg))
    g.add_node("backtest_var", partial(nodes.backtest_var, cfg=cfg))
    g.add_node("zscore", partial(nodes.zscore, cfg=cfg))
    g.add_node("iforest", partial(nodes.iforest, cfg=cfg))
    g.add_node("merge_anomalies", nodes.merge_anomalies)
    g.add_node("select_escalations", partial(nodes.select_escalations, cfg=cfg))
    if llm is not None and investigate:
        investigator = build_investigator(cfg, llm, clock=clock)
        g.add_node(
            "investigate",
            partial(
                nodes.investigate,
                cfg=cfg,
                investigator=investigator,
                log=investigation_log,
                clock=clock,
                progress=progress,
            ),
        )
    if llm is not None:
        g.add_node(
            "write_commentary",
            partial(nodes.write_commentary, cfg=cfg, llm=llm, clock=clock, progress=progress),
        )
        g.add_node(
            "review_commentary",
            partial(nodes.review_commentary, cfg=cfg, llm=llm, clock=clock, progress=progress),
        )
        g.add_node("guardrail_check", partial(nodes.guardrail_check, cfg=cfg, log=review_log))

    dq = partial(data_quality_router, cfg=cfg)
    g.add_edge(START, "fetch_data")
    g.add_conditional_edges("fetch_data", dq, _DATA_QUALITY_PATHS)
    g.add_conditional_edges("refetch", dq, _DATA_QUALITY_PATHS)
    g.add_edge("abort_run", END)
    g.add_edge("compute_risk", "backtest_var")
    g.add_conditional_edges("backtest_var", partial(_detectors, cfg=cfg), ["zscore", "iforest"])
    # Separate edges, not add_edge([...], ...): on "zscore" the forest never
    # runs, and a join would wait for it forever. On "both" the two run in
    # the same step, so merge_anomalies still runs once, after both.
    g.add_edge("zscore", "merge_anomalies")
    g.add_edge("iforest", "merge_anomalies")
    g.add_edge("merge_anomalies", "select_escalations")
    if llm is None:
        g.add_conditional_edges("select_escalations", _end, [END])
    else:
        if not investigate:  # ablation: escalated tickers go to the writer uninvestigated
            g.add_edge("select_escalations", "write_commentary")
        else:
            router = partial(escalation_router, cfg=cfg)
            g.add_conditional_edges("select_escalations", router, ["investigate", "write_commentary"])
            # Every Send branch finishes in the same step, so the writer runs once, after all of them.
            g.add_edge("investigate", "write_commentary")
        g.add_conditional_edges(
            "write_commentary", nodes.after_writer, {"review_commentary": "review_commentary", "end": END}
        )
        g.add_conditional_edges(
            "review_commentary", nodes.after_review, {"guardrail_check": "guardrail_check", "end": END}
        )
        # The self-correction cycle: a failed check goes back to the writer, up to max_corrections.
        g.add_conditional_edges(
            "guardrail_check",
            partial(correction_router, cfg=cfg),
            {"write_commentary": "write_commentary", "end": END},
        )
    return g.compile()


def initial_state(
    cfg: RiskPilotConfig, as_of: dt.date | None = None, *, run_deadline: float | None = None
) -> RiskPilotState:
    """The run's inputs (§9), all taken from ``cfg`` so nodes and state agree.

    ``as_of`` None means the config's ``as_of``, then today: ``fetch_data``
    resolves it and writes the date back to state. ``run_deadline`` is the
    clock reading past which no LLM stage starts (§17.1); None, no budget.
    """
    return {
        "tickers": list(cfg.portfolio_tickers),
        "weights": {t: cfg.portfolio.weights[t] for t in cfg.portfolio_tickers},
        "lookback_days": cfg.portfolio.lookback_days,
        "as_of": as_of or cfg.portfolio.as_of,
        "anomalies": [],
        "investigations": [],
        "correction_attempts": 0,
        "run_deadline": run_deadline,
        "errors": [],
    }


def budget_seconds(cfg: RiskPilotConfig) -> float:
    """The whole-run budget from config (``investigator.whole_run_budget_seconds``)."""
    return float(cfg.thresholds.investigator.whole_run_budget_seconds)


def run(
    cfg: RiskPilotConfig,
    *,
    as_of: dt.date | None = None,
    fetch: nodes.Fetch = nodes.default_fetch,
    llm: LLM | None = None,
    investigation_log: nodes.InvestigationLogger | None = None,
    review_log: nodes.ReviewLogger | None = None,
    budget: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    investigate: bool = True,
) -> RiskPilotState:
    """Build the graph and invoke it once; returns the final state.

    ``budget`` seconds (normally `budget_seconds`) sets ``run_deadline`` from
    now; None runs without one."""
    graph = build_graph(
        cfg,
        fetch=fetch,
        llm=llm,
        investigation_log=investigation_log,
        review_log=review_log,
        clock=clock,
        investigate=investigate,
    )
    deadline = None if budget is None else clock() + budget
    return graph.invoke(initial_state(cfg, as_of, run_deadline=deadline))


# --------------------------------------------------------------------------
# Headless printout: formatting only, every figure is read from state
# --------------------------------------------------------------------------


def _pct(x: float) -> str:
    return "—" if pd.isna(x) else f"{x:.2%}"


def format_result(state: RiskPilotState) -> str:
    """A plain-text report of a final state."""
    out: list[str] = []
    panel = state.get("panel")
    dq = state.get("data_quality") or {}
    out.append(f"RiskPilot deterministic run, as_of {state.get('as_of')}")
    if panel is not None:
        out.append(
            f"data: {dq.get('n_rows', len(panel.adj_close))} price rows × "
            f"{panel.adj_close.shape[1]} tickers, last data {panel.last_data_date}, "
            f"stale={dq.get('stale')}, refetches={state.get('refetch_count', 0)}"
        )
        for t, why in panel.unavailable.items():
            out.append(f"  unavailable {t}: {why}")
    for err in state.get("errors") or []:
        out.append(f"ERROR: {err}")
    snap = state.get("snapshot")
    if snap is None:
        out.append("no snapshot: the run stopped before compute_risk")
        return "\n".join(out)

    p = snap.portfolio
    out += [
        "",
        "Portfolio",
        f"  VaR 95% historical {_pct(p.portfolio_var_95)}  (var-cov {_pct(p.portfolio_var_95_vcv)},"
        f" divergence {p.vcv_divergence:+.2%})",
        f"  VaR 99% historical {_pct(p.portfolio_var_99)}",
        f"  vol {_pct(p.portfolio_vol)}  diversification benefit {_pct(p.diversification_benefit)}"
        f"  mean pairwise corr {p.mean_pairwise_corr:.2f}",
        "",
        "Per asset",
    ]
    table = pd.DataFrame(
        {
            t: {
                "weight": p.weights[t],
                "VaR95": a.var_95,
                "VaR99": a.var_99,
                "vol20": a.vol_20d,
                "vol60": a.vol_60d,
                "Δvol20": a.change["vol_20d"],
                "kurt": a.excess_kurtosis,
                "obs": a.n_observations,
            }
            for t, a in snap.per_asset.items()
        }
    ).T
    fmt = {c: _pct for c in ("weight", "VaR95", "VaR99", "vol20", "vol60", "Δvol20")}
    fmt |= {"kurt": "{:.1f}".format, "obs": lambda n: f"{int(n)}"}
    out.append(table.to_string(formatters=fmt))

    out += ["", "Backtest (95% VaR, out of sample)"]
    for t, b in (state.get("backtest") or {}).items():
        out.append(
            f"  {t:6} {b.status:13} breaches {b.n_breaches}/{b.expected_breaches:.1f}"
            f"  p_uc={b.p_value_uc:.3f}  independent={b.independent}"
            + ("  (low power)" if b.low_power_warning else "")
        )

    merged = state.get("merged_anomalies") or []
    by_agreement = Counter(r.agreement for r in merged)
    out += [
        "",
        f"Anomalies: method {state.get('anomaly_method')}, {len(merged)} merged "
        f"({', '.join(f'{k} {v}' for k, v in sorted(by_agreement.items())) or 'none'})",
    ]
    for r in merged[:10]:
        out.append(
            f"  {r.ticker:6} {r.observed_on} {r.metric:12} {r.agreement:12} {r.severity:6}"
            f" score={r.score:+.3f}"
        )
    if len(merged) > 10:
        out.append(f"  … {len(merged) - 10} more")

    escalations = state.get("escalations") or []
    out += ["", f"Escalations: {len(escalations)}"]
    for e in escalations:
        a = e.trigger["anomaly"]
        why = f"{a.observed_on} {a.metric} {a.agreement}" if a is not None else "backtest"
        out.append(f"  {e.ticker:6} {e.source:16} {e.priority:6} {why}")

    investigations = state.get("investigations") or []
    if investigations:
        out += ["", f"Investigations: {len(investigations)}"]
        for r in investigations:
            out.append(
                f"  {r.ticker:6} {r.hypothesis:14} {r.confidence:6} {r.terminated_by:13}"
                f" {r.n_iterations} tool calls"
            )
    draft = state.get("draft")
    if draft is not None:
        review = state.get("review")
        verdict = "no review" if review is None else review.verdict + (" (inconclusive)" if review.inconclusive else "")
        report = state.get("guardrail")
        check = "not run" if report is None else ("passed" if report.passed else "FAILED, rendered flagged")
        if state.get("correction_attempts"):
            check += f", after {state['correction_attempts']} correction(s)"
        out += ["", f"Commentary ({draft.model}; reviewer: {verdict}; guardrail: {check})"]
        final = state.get("final_commentary") or {"portfolio_summary": draft.portfolio_summary, **draft.per_asset}
        out += [f"  {k}: {text}" for k, text in final.items()]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the deterministic RiskPilot graph.")
    parser.add_argument("--as-of", type=dt.date.fromisoformat, default=None)
    parser.add_argument("-v", "--verbose", action="store_true", help="log cache and routing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    print(format_result(run(load_config(), as_of=args.as_of)))


if __name__ == "__main__":
    main()
