"""Prices → log returns over the full universe (Design §10.1). Pure: no I/O.

``log_returns[t] = ln(adj_close[t] / adj_close[t-1])``, always from *adjusted*
close: raw close shows a fake −50% "return" on a 2:1 split and a fake drop
on every ex-dividend date, which the anomaly detectors would then flag.

Returns cover every universe ticker, because the diagnostic tools need the
benchmark and peer series, not just the holdings. A ticker needs
``min_observations`` valid returns:

- a **context** ticker below it is dropped and recorded in
  ``panel.unavailable`` (graceful degradation);
- a **holding** below it, or missing entirely, stops the run with
  `InsufficientHistoryError`. Dropping it would mean renormalizing the
  weights, which §16 forbids.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from riskpilot.models import MarketPanel


class InsufficientHistoryError(ValueError):
    """One or more holdings lack ``min_observations`` valid returns.

    ``short`` maps each such holding to its valid-return count (0 when the
    holding is missing from the panel altogether).
    """

    def __init__(self, short: dict[str, int], min_observations: int, reasons: dict[str, str]):
        self.short = dict(short)
        self.min_observations = min_observations
        lines = []
        for ticker, n in short.items():
            detail = f"{n} valid return observations, below min_observations={min_observations}"
            if ticker in reasons:
                detail += f" ({reasons[ticker]})"
            lines.append(f"  - holding {ticker}: {detail}")
        super().__init__(
            "Cannot compute portfolio risk; fix the symbol or remove it from the "
            "config (weights are never renormalized):\n" + "\n".join(lines)
        )


@dataclass(frozen=True)
class ReturnsResult:
    returns: pd.DataFrame  # [dates × tickers] log returns, first row dropped
    panel: MarketPanel  # input panel minus dropped context tickers, which
    # are recorded in its `unavailable`
    dropped: dict[str, str]  # context ticker → reason, dropped by this step


def log_returns(adj_close: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns; the first (all-NaN) row is dropped.

    Gaps are not filled: a missing price yields NaN returns either side of it,
    never a fabricated zero. Non-positive prices are bad data and become NaN
    rather than ±inf.
    """
    prices = adj_close.where(adj_close > 0)
    return np.log(prices / prices.shift(1)).iloc[1:]


def observation_counts(returns: pd.DataFrame) -> pd.Series:
    """Valid (non-NaN) return observations per ticker."""
    return returns.notna().sum()


def short_holdings(panel: MarketPanel, min_observations: int) -> dict[str, int]:
    """Holdings that are absent or have fewer than ``min_observations`` valid returns.

    Shared with ``data_quality_router`` (§11.1) so the router and this step
    agree on what "missing" means.
    """
    counts = observation_counts(log_returns(panel.adj_close))
    short = {}
    for ticker in panel.portfolio_tickers:
        n = int(counts.get(ticker, 0))
        if n < min_observations:
            short[ticker] = n
    return short


def compute_returns(panel: MarketPanel, min_observations: int) -> ReturnsResult:
    """Log returns for every universe ticker with enough history.

    Raises `InsufficientHistoryError` naming every short or missing holding.
    The input panel is not modified.
    """
    short = short_holdings(panel, min_observations)
    if short:
        raise InsufficientHistoryError(short, min_observations, panel.unavailable)

    returns = log_returns(panel.adj_close)
    counts = observation_counts(returns)
    dropped = {
        t: (
            f"{int(counts[t])} valid return observations, "
            f"below min_observations={min_observations}"
        )
        for t in returns.columns
        if t not in panel.portfolio_tickers and counts[t] < min_observations
    }
    keep = [t for t in returns.columns if t not in dropped]

    new_panel = panel
    if dropped:
        new_panel = dataclasses.replace(
            panel,
            adj_close=panel.adj_close[keep],
            volume=panel.volume[[t for t in panel.volume.columns if t not in dropped]],
            unavailable={**panel.unavailable, **dropped},
        )
    return ReturnsResult(returns=returns[keep], panel=new_panel, dropped=dropped)
