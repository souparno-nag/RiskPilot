"""Anomaly detection: trailing z-score and isolation forest, then merge (Design §10.4).

Pure: no I/O.

**Window.** Detection covers the last ``lookback_days`` rows, the same
window as the risk metrics. The warm-up rows before it only feed the
trailing baselines (20-day vol, the ``zscore_window`` z-score baseline,
volume baseline), so the first lookback day already has full history.
Holdings only: context tickers are never scanned, so they can never
escalate.

**Z-score** on daily log returns (``metric="return"``) and on annualized
20-day volatility (``metric="vol_20d"``)::

    base = series.shift(1).rolling(zscore_window)    # the W days BEFORE t
    z    = (series - base.mean()) / base.std()

flagged when ``|z| > threshold``; severity ``high`` above 4, ``medium``
above 3.5, else ``low``. ``score`` is the signed z.

**Isolation forest** on ``[ret, vol_20d, vol_chg, volume_z]``, standardized,
``IsolationForest(contamination, random_state)``. ``volume_z`` is the
trailing z-score of *log* volume (volume is multiplicative and right-skewed;
a raw z-score is dominated by a few days). Days with a missing feature are
left out of the fit. ``score`` is sklearn's ``score_samples``: lower is more
anomalous (it is the negated anomaly score of the original paper). The raw
scores for *every* scored day are kept in `IForestScan.scores`, because
escalation path (b) ranks a record against the ticker's whole score
distribution (§11.3); the clamped severity can't express "extreme tail".

**Merge** (`merge_anomalies`): a (ticker, date) flagged by both detectors
→ the z-score record(s) get ``agreement="both"`` and severity promoted one
level, and the forest's record for that day is absorbed. Z-score only →
``zscore_only``. Forest only → ``iforest_only`` with severity clamped to
``low``. The merged list is complete and ranked; `top_anomalies` applies the
per-asset cap for the writer. The cap is kept separate so escalation, which
looks at recent records, never loses one to it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from riskpilot.models import AnomalyRecord

TRADING_DAYS_PER_YEAR = 252
VOL_WINDOW = 20  # the vol_20d series, as in AssetRisk
SEVERITY_HIGH = 4.0  # |z| above this → "high" (§10.4)
SEVERITY_MEDIUM = 3.5  # |z| above this → "medium"
FEATURES = ("ret", "vol_20d", "vol_chg", "volume_z")

_SEVERITIES = ("low", "medium", "high")
_AGREEMENT_RANK = {"both": 0, "zscore_only": 1, "iforest_only": 2}


# --------------------------------------------------------------------------
# Series helpers
# --------------------------------------------------------------------------


def rolling_vol(returns: pd.Series, window: int = VOL_WINDOW) -> pd.Series:
    """Annualized rolling std of returns (the daily ``vol_20d`` series)."""
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def trailing_zscore(series: pd.Series, window: int) -> pd.Series:
    """z of each value against the ``window`` values before it (day t excluded).

    NaN until ``window`` prior values exist, and where the baseline is flat.
    """
    base = series.shift(1).rolling(window)
    std = base.std()
    return ((series - base.mean()) / std.where(std > 0)).rename(series.name)


def severity_for(z: float) -> str:
    a = abs(z)
    if a > SEVERITY_HIGH:
        return "high"
    if a > SEVERITY_MEDIUM:
        return "medium"
    return "low"


def _promote(severity: str) -> str:
    return _SEVERITIES[min(_SEVERITIES.index(severity) + 1, len(_SEVERITIES) - 1)]


def _check_holdings(frame: pd.DataFrame, tickers: Sequence[str], what: str) -> None:
    missing = [t for t in tickers if t not in frame.columns]
    if missing:
        raise KeyError(f"holdings missing from {what}: {missing}")


# --------------------------------------------------------------------------
# Z-score detector
# --------------------------------------------------------------------------


def detect_zscore(
    returns: pd.DataFrame,
    tickers: Sequence[str],
    *,
    lookback_days: int,
    zscore_window: int,
    threshold: float,
) -> list[AnomalyRecord]:
    """Z-score flags on returns and ``vol_20d`` for each holding, lookback window only."""
    _check_holdings(returns, tickers, "returns")
    records = []
    for ticker in tickers:
        r = returns[ticker]
        for metric, series in (("return", r), ("vol_20d", rolling_vol(r))):
            z = trailing_zscore(series, zscore_window).iloc[-lookback_days:]
            values = series.iloc[-lookback_days:]
            for date in z.index[z.abs() > threshold]:
                records.append(
                    AnomalyRecord(
                        ticker=ticker,
                        observed_on=date.date(),
                        method="zscore",
                        metric=metric,
                        value=float(values[date]),
                        score=float(z[date]),
                        severity=severity_for(z[date]),
                        agreement="zscore_only",
                    )
                )
    return records


# --------------------------------------------------------------------------
# Isolation forest
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class IForestScan:
    records: list[AnomalyRecord]  # flagged days, agreement="iforest_only"
    scores: dict[str, pd.Series]  # ticker → raw score_samples for every
    # scored day in the window (lower = more anomalous). Escalation path (b)
    # ranks a record against these (§11.3).


def anomaly_features(returns: pd.Series, volume: pd.Series, *, zscore_window: int) -> pd.DataFrame:
    """The forest's features for one ticker, on the returns index (full history)."""
    vol = rolling_vol(returns)
    log_volume = np.log(volume.reindex(returns.index).where(lambda v: v > 0))
    return pd.DataFrame(
        {
            "ret": returns,
            "vol_20d": vol,
            "vol_chg": vol / vol.shift(1) - 1,
            "volume_z": trailing_zscore(log_volume, zscore_window),
        }
    )


def detect_iforest(
    returns: pd.DataFrame,
    volume: pd.DataFrame,
    tickers: Sequence[str],
    *,
    lookback_days: int,
    zscore_window: int,
    contamination: float,
    random_state: int,
) -> IForestScan:
    """Isolation-forest flags per holding, fit on that holding's lookback window.

    ``volume`` is `MarketPanel.volume` (price-row index; aligned to returns
    here). Deterministic for a fixed ``random_state``.
    """
    _check_holdings(returns, tickers, "returns")
    _check_holdings(volume, tickers, "volume")
    records: list[AnomalyRecord] = []
    scores: dict[str, pd.Series] = {}
    for ticker in tickers:
        feats = anomaly_features(returns[ticker], volume[ticker], zscore_window=zscore_window)
        window = feats.iloc[-lookback_days:].replace([np.inf, -np.inf], np.nan).dropna()
        if len(window) < 2:
            continue
        x = StandardScaler().fit_transform(window[list(FEATURES)].to_numpy())
        forest = IsolationForest(contamination=contamination, random_state=random_state).fit(x)
        raw = pd.Series(forest.score_samples(x), index=window.index, name=ticker)
        scores[ticker] = raw
        for date in window.index[forest.predict(x) == -1]:
            records.append(
                AnomalyRecord(
                    ticker=ticker,
                    observed_on=date.date(),
                    method="iforest",
                    metric="multivariate",
                    value=float(window.at[date, "ret"]),  # the day's return, for display
                    score=float(raw[date]),
                    severity="low",
                    agreement="iforest_only",
                )
            )
    return IForestScan(records=records, scores=scores)


# --------------------------------------------------------------------------
# Merge and rank
# --------------------------------------------------------------------------


def _strength(r: AnomalyRecord) -> float:
    """Bigger = more anomalous, comparable within one method."""
    return abs(r.score) if r.method == "zscore" else -r.score


def _rank_key(r: AnomalyRecord):
    return (
        _AGREEMENT_RANK[r.agreement],
        -_SEVERITIES.index(r.severity),
        -_strength(r),
        -r.observed_on.toordinal(),  # more recent first on a tie
    )


def rank_anomalies(records: Iterable[AnomalyRecord]) -> list[AnomalyRecord]:
    """``both`` → ``zscore_only`` → ``iforest_only``, then severity, then strength."""
    return sorted(records, key=_rank_key)


def merge_anomalies(records: Iterable[AnomalyRecord]) -> list[AnomalyRecord]:
    """Combine both detectors' records with an ``agreement`` label; full list, ranked.

    Input is the ``anomalies`` reducer's contents (either or both methods).
    """
    records = list(records)
    z_days = {(r.ticker, r.observed_on) for r in records if r.method == "zscore"}
    f_days = {(r.ticker, r.observed_on) for r in records if r.method == "iforest"}
    merged = []
    for r in records:
        day = (r.ticker, r.observed_on)
        if r.method == "zscore":
            if day in f_days:
                r = dataclasses.replace(r, agreement="both", severity=_promote(r.severity))
            else:
                r = dataclasses.replace(r, agreement="zscore_only")
        elif day in z_days:
            continue  # absorbed into the z-score record(s) for that day
        else:
            r = dataclasses.replace(r, agreement="iforest_only", severity="low")
        merged.append(r)
    return rank_anomalies(merged)


def top_anomalies(records: Iterable[AnomalyRecord], top_n: int) -> list[AnomalyRecord]:
    """At most ``top_n`` per ticker, by rank: what the Commentary Writer sees."""
    out, seen = [], {}
    for r in rank_anomalies(records):
        if seen.get(r.ticker, 0) < top_n:
            out.append(r)
            seen[r.ticker] = seen.get(r.ticker, 0) + 1
    return out
