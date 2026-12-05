"""Escalation done-when check (Design §11.3, tasks T3.2).

Runs the deterministic pipeline for each ``as_of`` on real data (fetch_panel
through yfinance and the parquet cache): returns → snapshot → backtest →
anomaly_method_router → detectors → the select_escalations node. Prints which
holdings are eligible by each path, and which are dispatched after the
``max_investigations`` cap.

    .venv/bin/python eval/escalation_check.py                 # Mar 2020 + mid-2017
    .venv/bin/python eval/escalation_check.py 2022-06-17 ...  # any dates
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.adapters.market_data import fetch_panel  # noqa: E402
from riskpilot.core import escalation  # noqa: E402
from riskpilot.core.anomaly import detect_iforest, detect_zscore, merge_anomalies  # noqa: E402
from riskpilot.core.backtest import run_backtests  # noqa: E402
from riskpilot.core.returns import compute_returns  # noqa: E402
from riskpilot.core.risk import compute_snapshot  # noqa: E402
from riskpilot.graph.nodes import select_escalations  # noqa: E402
from riskpilot.graph.routers import anomaly_method_router  # noqa: E402

DEFAULT_DATES = (dt.date(2020, 3, 20), dt.date(2017, 6, 30))
SOURCES = ("anomaly_high", "iforest_extreme", "backtest_failure")


def deterministic_state(cfg, as_of: dt.date, *, method: str | None = None) -> dict:
    """The state select_escalations would see. ``method`` overrides the router."""
    th = cfg.thresholds
    lookback = cfg.portfolio.lookback_days
    tickers = list(cfg.portfolio_tickers)
    panel = fetch_panel(cfg, as_of=as_of)
    result = compute_returns(panel, th.min_observations)
    returns = result.returns
    snapshot = compute_snapshot(
        returns,
        cfg.portfolio.weights,
        as_of=panel.as_of,
        lookback_days=lookback,
        direction_lag_days=th.direction_lag_days,
    )
    backtest = run_backtests(
        returns,
        tickers,
        window=th.backtest_window,
        lookback_days=lookback,
        confidence=0.95,
        kupiec_alpha=th.kupiec_alpha,
        christoffersen_alpha=th.christoffersen_alpha,
        min_breaches_for_conclusive=th.min_breaches_for_conclusive,
        low_power_breach_threshold=th.low_power_breach_threshold,
    )
    state = {"panel": panel, "returns": returns, "snapshot": snapshot, "backtest": backtest}
    routed = anomaly_method_router(state, cfg)
    method = method or routed
    anomalies = detect_zscore(
        returns,
        tickers,
        lookback_days=lookback,
        zscore_window=th.zscore_window,
        threshold=th.zscore_threshold,
    )
    scores = None
    if method == "both":
        scan = detect_iforest(
            returns,
            result.panel.volume,
            tickers,
            lookback_days=lookback,
            zscore_window=th.zscore_window,
            contamination=th.iforest_contamination,
            random_state=th.iforest_random_state,
        )
        anomalies += scan.records
        scores = scan.scores
    return {
        **state,
        "anomaly_method": method,
        "routed_method": routed,
        "anomalies": anomalies,
        "iforest_scores": scores,
    }


def describe(e) -> str:
    a, bt = e.trigger["anomaly"], e.trigger["backtest"]
    parts = [f"{e.ticker:5} {e.source:16} {e.priority:6}"]
    if a is not None:
        parts.append(
            f"{a.observed_on} {a.metric} {a.agreement} {a.severity} score={a.score:+.3f}"
        )
    if "iforest_threshold" in e.trigger:
        parts.append(
            f"(forest score {e.trigger['iforest_score']:+.3f}, "
            f"0.5% cutoff {e.trigger['iforest_threshold']:+.3f})"
        )
    if bt is not None:
        parts.append(
            f"| backtest {bt.status} {bt.n_breaches}/{bt.expected_breaches:.1f}"
            f"{'' if bt.independent else ' clustered'}"
        )
    return " ".join(parts)


def report(cfg, as_of: dt.date) -> None:
    esc_cfg = cfg.thresholds.escalation
    state = deterministic_state(cfg, as_of)
    recent_since = escalation.recency_cutoff(state["returns"].index, esc_cfg.recency_window_days)
    merged = merge_anomalies(state["anomalies"])
    eligible = escalation.eligible_escalations(
        merged,
        state["backtest"],
        state["iforest_scores"],
        cfg.portfolio_tickers,
        recent_since=recent_since,
        iforest_percentile=esc_cfg.iforest_escalation_percentile,
        breach_excess_multiple=esc_cfg.breach_excess_multiple,
    )
    out = select_escalations({**state, "merged_anomalies": merged}, cfg)
    recent = [r for r in merged if r.observed_on >= recent_since]

    print(f"## as_of {as_of}")
    print(f"anomaly method: {state['anomaly_method']}  (recent since {recent_since})")
    print(f"anomalies: {len(merged)} merged, {len(recent)} in the recency window")
    for t, bt in state["backtest"].items():
        print(
            f"  backtest {t:5} {bt.status:13} breaches {bt.n_breaches}/{bt.expected_breaches:.1f}"
            f" independent={bt.independent}"
        )
    by_path = Counter(e.source for e in eligible)
    sent = Counter(e.source for e in out["escalations"])
    print(f"eligible: {len(eligible)}  dispatched: {len(out['escalations'])}")
    for s in SOURCES:
        print(f"  {s:16} eligible {by_path[s]}  dispatched {sent[s]}")
    for e in eligible:
        mark = "→" if e in out["escalations"] else " "
        print(f"  {mark} {describe(e)}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dates", nargs="*", type=dt.date.fromisoformat)
    args = parser.parse_args()
    cfg = load_config()
    for d in args.dates or DEFAULT_DATES:
        report(cfg, d)


if __name__ == "__main__":
    main()
