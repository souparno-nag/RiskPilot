"""Recent context for the commentary writer (Design §12.2). Pure: no I/O.

Mostly words, so the writer can say "low volatility" or "the market fell"
without new figures for the guardrail to verify. The one figure, a large
recent fall, is returned with its date so the guardrail can check it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from riskpilot.models import BacktestResult, RiskSnapshot

# Wording bands, not risk thresholds (§12.2).
VOL_WINDOW = 20
VOL_BANDS = ((0.10, "very low"), (0.30, "low"), (0.70, "typical"), (0.90, "high"))
TOP_BAND = "very high"
BREACH_WINDOW = 20  # trading days
BUNCHED_AT = 3  # about 1 breach is expected in 20 days at 95%
FLAT = 0.01  # a benchmark move within ±1% is "roughly flat"


def volatility_level(returns: pd.Series, lookback_days: int) -> str | None:
    """Where the latest 20-day volatility sits in its own lookback history."""
    vol = returns.rolling(VOL_WINDOW).std().iloc[-lookback_days:].dropna()
    if vol.empty:
        return None
    rank = float((vol < vol.iloc[-1]).mean())
    return next((word for top, word in VOL_BANDS if rank < top), TOP_BAND)


def direction(returns: pd.Series, days: int) -> str | None:
    """Rising, falling or roughly flat over the last ``days`` log returns."""
    window = returns.iloc[-days:].dropna()
    if window.empty:
        return None
    total = float(window.sum())
    return "roughly flat" if abs(total) <= FLAT else ("rising" if total > 0 else "falling")


def large_fall(returns: pd.Series, var_99: float, days: int) -> tuple[str, float] | None:
    """The worst recent daily return, if beyond the 99% VaR (a 1-in-100 day)."""
    window = returns.iloc[-days:].dropna()
    if window.empty or window.min() >= -var_99:
        return None
    day = window.idxmin()
    return day.date().isoformat(), float(window.loc[day])


def recent_context(
    returns: pd.DataFrame,
    snapshot: RiskSnapshot,
    backtest: Mapping[str, BacktestResult],
    *,
    benchmark: str,
    weights: Mapping[str, float],
    lookback_days: int,
    recent_days: int,
) -> dict:
    """``{"portfolio": {...}, "per_asset": {ticker: {...}}}`` of recent context."""
    holdings: Sequence[str] = list(snapshot.per_asset)
    recent_start = returns.index[-min(BREACH_WINDOW, len(returns.index))].date()
    per_asset = {}
    for t in holdings:
        entry: dict = {"volatility_level": volatility_level(returns[t], lookback_days)}
        fall = large_fall(returns[t], snapshot.per_asset[t].var_99, recent_days)
        if fall:
            entry["large_recent_fall"] = fall
        if t in backtest:
            n = sum(d >= recent_start for d in backtest[t].breach_dates)
            entry["breaches_bunched_recently"] = n >= BUNCHED_AT
        per_asset[t] = entry
    book = sum(returns[t] * weights[t] for t in holdings)
    portfolio = {"volatility_level": volatility_level(book, lookback_days)}
    if benchmark in returns.columns:
        portfolio["market_last_week"] = direction(returns[benchmark], recent_days)
        portfolio["market_last_month"] = direction(returns[benchmark], BREACH_WINDOW)
    return {"portfolio": portfolio, "per_asset": per_asset}
