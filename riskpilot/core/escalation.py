"""Escalation: which holdings get an investigation, at what priority (Design §11.3).

Pure: no I/O, no config import. The ``select_escalations`` graph node passes
the thresholds in. Three OR-ed eligibility paths, checked in this order:

(a) ``anomaly_high``: a recent anomaly with ``severity == "high"`` and
    ``agreement`` in ``("both", "zscore_only")``;
(b) ``iforest_extreme``: a recent ``iforest_only`` anomaly whose isolation
    score is at or below the ``iforest_percentile`` quantile of that
    ticker's *whole-window* scores (lower ``score_samples`` = more
    anomalous);
(c) ``backtest_failure``: the backtest is ``"miscalibrated"`` *and*
    ``n_breaches > breach_excess_multiple × expected_breaches``. Window-level,
    so not recency-filtered. A Kupiec p-value alone is never a trigger.

"Recent" means observed on or after ``recent_since``, the first of the last
``recency_window_days`` trading days (`recency_cutoff`). Detection scans the
whole lookback window; escalation asks whether something is happening now.

Priority: an anomaly path is ``high`` when the backtest corroborates it
(breach excess, or clustered breaches) and ``medium`` otherwise; the backtest
path alone is ``low``. Ranking: priority, then the triggering anomaly's
severity, then its strength (|z|, or how far below zero the isolation score
is; for path (c) the breach ratio), then portfolio order. The top
``max_investigations`` are dispatched.

Only ``portfolio_tickers`` are considered: a context ticker can never
escalate, whatever records or backtests are passed in (requirements §4.1).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from riskpilot.core.anomaly import rank_anomalies
from riskpilot.models import AnomalyRecord, BacktestResult, Escalation

__all__ = [
    "PRIORITIES",
    "recency_cutoff",
    "breach_excess",
    "iforest_threshold",
    "escalation_for",
    "eligible_escalations",
    "select_escalations",
]

PRIORITIES = ("high", "medium", "low")
_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}


def recency_cutoff(trading_days: pd.DatetimeIndex, recency_window_days: int) -> dt.date:
    """The first of the last ``recency_window_days`` trading days.

    ``trading_days`` is the returns index: the data's own calendar, so
    holidays are skipped, and a live run before the close counts back from
    the last completed session rather than from an unfinished today.
    """
    if recency_window_days < 1:
        raise ValueError("recency_window_days must be at least 1")
    if len(trading_days) == 0:
        raise ValueError("no trading days to measure recency from")
    return trading_days[-min(recency_window_days, len(trading_days))].date()


def breach_excess(bt: BacktestResult | None, multiple: float) -> bool:
    """More breaches than ``multiple`` × expected."""
    return bt is not None and bt.n_breaches > multiple * bt.expected_breaches


def iforest_threshold(scores: pd.Series, percentile: float) -> float:
    """The ``percentile`` quantile of a ticker's isolation scores.

    ``percentile`` is a fraction (0.005 = 0.5%), not 0–100.
    """
    return float(np.quantile(scores.dropna().to_numpy(), percentile))


def _corroborated(bt: BacktestResult | None, multiple: float) -> bool:
    return bt is not None and (breach_excess(bt, multiple) or not bt.independent)


def escalation_for(
    ticker: str,
    anomalies: Iterable[AnomalyRecord],
    backtest: BacktestResult | None,
    iforest_scores: pd.Series | None,
    *,
    recent_since: dt.date,
    iforest_percentile: float,
    breach_excess_multiple: float,
) -> Escalation | None:
    """The `Escalation` for one ticker, or None if no path fires.

    ``anomalies`` are merged records (`merge_anomalies`); only this ticker's
    are used. ``trigger`` holds the evidence: the path, the triggering
    anomaly (None for path c), the backtest, the recency cutoff, whether the
    backtest corroborates, and for path (b) the score threshold.
    """
    recent = [r for r in anomalies if r.ticker == ticker and r.observed_on >= recent_since]
    corroborated = _corroborated(backtest, breach_excess_multiple)
    base = {"backtest": backtest, "recent_since": recent_since, "corroborated": corroborated}
    anomaly_priority = "high" if corroborated else "medium"

    # (a) confirmed univariate spike
    high = [r for r in recent if r.severity == "high" and r.agreement in ("both", "zscore_only")]
    if high:
        return Escalation(
            ticker=ticker,
            source="anomaly_high",
            priority=anomaly_priority,
            trigger={**base, "path": "a", "anomaly": rank_anomalies(high)[0]},
        )

    # (b) extreme multivariate outlier. The percentile is over the FULL
    # window's scores; only the candidate record has to be recent.
    forest = [r for r in recent if r.agreement == "iforest_only"]
    if forest and iforest_scores is not None and iforest_scores.notna().any():
        cutoff = iforest_threshold(iforest_scores, iforest_percentile)
        extreme = [r for r in forest if r.score <= cutoff]
        if extreme:
            return Escalation(
                ticker=ticker,
                source="iforest_extreme",
                priority=anomaly_priority,
                trigger={
                    **base,
                    "path": "b",
                    "anomaly": min(extreme, key=lambda r: r.score),
                    "iforest_threshold": cutoff,
                },
            )

    # (c) window-level model failure, no anomaly required
    if (
        backtest is not None
        and backtest.status == "miscalibrated"
        and breach_excess(backtest, breach_excess_multiple)
    ):
        return Escalation(
            ticker=ticker,
            source="backtest_failure",
            priority="low",
            trigger={**base, "path": "c", "anomaly": None},
        )
    return None


def _strength(e: Escalation) -> float:
    a = e.trigger["anomaly"]
    if a is None:  # path (c): how far over expectation the breaches are
        bt = e.trigger["backtest"]
        return bt.n_breaches / bt.expected_breaches if bt.expected_breaches else float("inf")
    return abs(a.score) if a.method == "zscore" else -a.score


def _rank_key(e: Escalation, order: Mapping[str, int]):
    a = e.trigger["anomaly"]
    severity = _SEVERITY_RANK[a.severity] if a is not None else len(_SEVERITY_RANK)
    return (PRIORITIES.index(e.priority), severity, -_strength(e), order[e.ticker])


def eligible_escalations(
    anomalies: Iterable[AnomalyRecord],
    backtest: Mapping[str, BacktestResult],
    iforest_scores: Mapping[str, pd.Series] | None,
    portfolio_tickers: Sequence[str],
    *,
    recent_since: dt.date,
    iforest_percentile: float,
    breach_excess_multiple: float,
) -> list[Escalation]:
    """Every eligible holding, ranked, before the ``max_investigations`` cap."""
    anomalies = list(anomalies)
    iforest_scores = iforest_scores or {}
    found = [
        e
        for t in portfolio_tickers
        if (
            e := escalation_for(
                t,
                anomalies,
                backtest.get(t),
                iforest_scores.get(t),
                recent_since=recent_since,
                iforest_percentile=iforest_percentile,
                breach_excess_multiple=breach_excess_multiple,
            )
        )
        is not None
    ]
    order = {t: i for i, t in enumerate(portfolio_tickers)}
    return sorted(found, key=lambda e: _rank_key(e, order))


def select_escalations(
    anomalies: Iterable[AnomalyRecord],
    backtest: Mapping[str, BacktestResult],
    iforest_scores: Mapping[str, pd.Series] | None,
    portfolio_tickers: Sequence[str],
    *,
    recent_since: dt.date,
    iforest_percentile: float,
    breach_excess_multiple: float,
    max_investigations: int,
) -> list[Escalation]:
    """The ranked escalations to dispatch: at most ``max_investigations``."""
    ranked = eligible_escalations(
        anomalies,
        backtest,
        iforest_scores,
        portfolio_tickers,
        recent_since=recent_since,
        iforest_percentile=iforest_percentile,
        breach_excess_multiple=breach_excess_multiple,
    )
    return ranked[:max_investigations]
