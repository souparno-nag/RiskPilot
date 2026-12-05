"""Single-asset and portfolio risk metrics, and the `RiskSnapshot` (Design §10.2).

Pure: no I/O.

Inputs are the log returns from `riskpilot.core.returns`. Those hold the
backtest's warm-up rows (``backtest_window``) *before* the lookback window, so
every metric here first cuts the series down to its last ``lookback_days``
rows. The warm-up exists only so the backtest has an estimation window before
its first test day; it is never part of the reported risk.

- **Historical VaR**: empirical percentile, sign-flipped so a loss is a
  positive number: ``var_95 = -np.percentile(r, 5)``.
- **Rolling volatility**: ``std`` of the last ``window`` returns, annualized
  by ``sqrt(252)``.
- **Excess kurtosis**: bias-corrected (pandas ``kurt``), 0 for a normal.
- **Change**: each metric minus the same metric on the window ending
  ``direction_lag_days`` rows earlier. That earlier window is also
  ``lookback_days`` long, so it reaches back into the warm-up rows; this is
  the one place they are read. It is the ground truth for "rose"/"fell"
  claims (§10.5).

Only portfolio tickers get an `AssetRisk`. Context tickers (benchmark, sector
ETFs, peers) are diagnostic inputs and never appear in the snapshot.

Gaps are not filled. A ticker's NaN returns inside a window are dropped, so
its metrics use its valid observations only (``n_observations`` counts them).

**Portfolio** (`portfolio_risk`): holdings only, current weights, never
renormalized.

- *Historical simulation* (primary): ``returns[holdings] @ w`` over the
  window, then the empirical percentile. Today's weights are applied to the
  whole window, so this answers "what would today's portfolio have done".
- *Variance-covariance* (secondary): ``1.645 · sqrt(wᵀΣw)``, zero mean.
  ``vcv_divergence = var_95 - var_95_vcv``.
- Portfolio math uses complete-case days: a day where any holding has no
  return is dropped, so the portfolio return, Σ and the correlations all come
  from the same rows and Σ stays positive semi-definite.
- ``diversification_benefit = Σ wᵢ·VaR95ᵢ − portfolio VaR95``, with each
  VaR95ᵢ equal to that asset's `AssetRisk.var_95`. Historical VaR isn't
  subadditive, so this can be negative on correct code: logged, not raised.
- The alignment check is on the parametric benefit instead,
  ``1.645 · (Σ|wᵢ|σᵢ − sqrt(wᵀΣw)) ≥ 0``, with σᵢ looked up by ticker. The
  triangle inequality guarantees it, so a violation means the weights, Σ and
  σ disagree about which ticker is which (`PortfolioAlignmentError`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import datetime as dt
import logging
from collections.abc import Mapping

import numpy as np
import pandas as pd

from riskpilot.models import AssetRisk, PortfolioRisk, RiskSnapshot

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252

# The AssetRisk fields these fill. thresholds.yaml's var_confidence and
# vol_windows must name the same levels; see `check_metric_config`.
VAR_LEVELS: dict[str, float] = {"var_95": 0.95, "var_99": 0.99}
VOL_WINDOWS: dict[str, int] = {"vol_20d": 20, "vol_60d": 60}
CHANGE_KEYS = ("vol_20d", "vol_60d", "var_95", "var_99")
PORTFOLIO_CHANGE_KEYS = (
    "portfolio_var_95",
    "portfolio_vol",
    "diversification_benefit",
    "mean_pairwise_corr",
)
Z_95 = 1.645  # 95th-percentile z-score, as written in §10.2
ALIGNMENT_TOLERANCE = 1e-12


class PortfolioAlignmentError(AssertionError):
    """The parametric diversification benefit is negative.

    Impossible for a correctly aligned weight vector, Σ and per-ticker σ
    (triangle inequality), so this is a bug, never a market condition.
    """


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------


def historical_var(returns: pd.Series | np.ndarray, confidence: float) -> float:
    """Historical VaR at ``confidence`` as a positive loss fraction.

    ``-percentile(returns, 100 * (1 - confidence))`` with numpy's default
    linear interpolation. NaNs are ignored; an empty series gives NaN.
    """
    r = np.asarray(returns, dtype="float64")
    r = r[~np.isnan(r)]
    if r.size == 0:
        return float("nan")
    return float(-np.percentile(r, 100 * (1 - confidence)))


def annualized_vol(returns: pd.Series, window: int) -> float:
    """Std of the last ``window`` valid returns × sqrt(252). NaN if too few."""
    r = returns.dropna()
    if len(r) < window:
        return float("nan")
    return float(r.rolling(window).std().iloc[-1] * np.sqrt(TRADING_DAYS_PER_YEAR))


def excess_kurtosis(returns: pd.Series) -> float:
    """Bias-corrected excess kurtosis (0 for a normal distribution)."""
    return float(returns.dropna().kurt())


def lookback_window(returns: pd.Series | pd.DataFrame, lookback_days: int, *, lag: int = 0):
    """The ``lookback_days`` rows ending ``lag`` rows before the last one.

    ``lag=0`` is the window ending at ``as_of``; ``lag=direction_lag_days``
    is the comparison window for `AssetRisk.change`. Rows, not valid
    observations: a gap shortens the window rather than shifting it back.
    """
    end = len(returns) - lag
    if end <= 0:
        return returns.iloc[0:0]
    return returns.iloc[max(0, end - lookback_days) : end]


# --------------------------------------------------------------------------
# Per-asset metrics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Metrics:
    var_95: float
    var_99: float
    vol_20d: float
    vol_60d: float
    excess_kurtosis: float
    latest_return: float
    n_observations: int


def _metrics(window: pd.Series) -> _Metrics:
    valid = window.dropna()
    return _Metrics(
        **{name: historical_var(valid, c) for name, c in VAR_LEVELS.items()},
        **{name: annualized_vol(valid, w) for name, w in VOL_WINDOWS.items()},
        excess_kurtosis=excess_kurtosis(valid),
        latest_return=float(valid.iloc[-1]) if len(valid) else float("nan"),
        n_observations=int(len(valid)),
    )


def asset_risk(
    ticker: str,
    returns: pd.Series,
    *,
    lookback_days: int,
    direction_lag_days: int,
) -> AssetRisk:
    """`AssetRisk` for one ticker from its full return series (warm-up included).

    Metrics use the last ``lookback_days`` rows. ``change[m]`` is the current
    value minus the value on the window ending ``direction_lag_days`` rows
    earlier; NaN when that window is too short to compute ``m``.
    """
    if lookback_days < 1 or direction_lag_days < 1:
        raise ValueError("lookback_days and direction_lag_days must be positive")
    now = _metrics(lookback_window(returns, lookback_days))
    prior = _metrics(lookback_window(returns, lookback_days, lag=direction_lag_days))
    return AssetRisk(
        ticker=ticker,
        var_95=now.var_95,
        var_99=now.var_99,
        vol_20d=now.vol_20d,
        vol_60d=now.vol_60d,
        latest_return=now.latest_return,
        n_observations=now.n_observations,
        excess_kurtosis=now.excess_kurtosis,
        change={k: getattr(now, k) - getattr(prior, k) for k in CHANGE_KEYS},
    )


def compute_asset_risks(
    returns: pd.DataFrame,
    portfolio_tickers: Sequence[str],
    *,
    lookback_days: int,
    direction_lag_days: int,
) -> dict[str, AssetRisk]:
    """`AssetRisk` for every holding, in portfolio order. Context tickers are skipped.

    ``returns`` is `ReturnsResult.returns`: the whole universe, warm-up rows
    included. A holding missing from it is a bug upstream (`compute_returns`
    raises first), so it raises ``KeyError`` here rather than being skipped.
    """
    missing = [t for t in portfolio_tickers if t not in returns.columns]
    if missing:
        raise KeyError(f"holdings missing from returns: {missing}")
    return {
        t: asset_risk(
            t,
            returns[t],
            lookback_days=lookback_days,
            direction_lag_days=direction_lag_days,
        )
        for t in portfolio_tickers
    }


def check_metric_config(var_confidence: Sequence[float], vol_windows: Sequence[int]) -> None:
    """Raise if thresholds.yaml asks for levels `AssetRisk` has no field for.

    `AssetRisk` has fixed fields (var_95/var_99, vol_20d/vol_60d), so the
    config can't add a level without a model change. Fail loudly instead of
    reporting a level nobody asked for.
    """
    if sorted(var_confidence) != sorted(VAR_LEVELS.values()) or sorted(vol_windows) != sorted(
        VOL_WINDOWS.values()
    ):
        raise ValueError(
            f"var_confidence={list(var_confidence)} and vol_windows={list(vol_windows)} "
            f"must be {sorted(VAR_LEVELS.values())} and {sorted(VOL_WINDOWS.values())}, "
            "the levels AssetRisk has fields for (design §8)"
        )


# --------------------------------------------------------------------------
# Portfolio
# --------------------------------------------------------------------------


def vcv_diversification_benefit(
    weights: Mapping[str, float], cov: pd.DataFrame, sigma: Mapping[str, float]
) -> float:
    """``1.645 · (Σ|wᵢ|σᵢ − sqrt(wᵀΣw))``; raises `PortfolioAlignmentError` if negative.

    Σ is read by label (``cov.loc[tickers, tickers]``) and σᵢ by ticker, so
    each side is aligned independently. ``|wᵢ|`` makes the bound hold for
    short positions too; for long-only weights it is §10.2's formula.
    """
    tickers = list(weights)
    w = np.array([weights[t] for t in tickers], dtype="float64")
    port_sigma = float(np.sqrt(max(w @ cov.loc[tickers, tickers].to_numpy() @ w, 0.0)))
    weighted_sigma = float(sum(abs(weights[t]) * sigma[t] for t in tickers))
    benefit = Z_95 * (weighted_sigma - port_sigma)
    if benefit < -ALIGNMENT_TOLERANCE:
        raise PortfolioAlignmentError(
            f"parametric diversification benefit is {benefit:.3e} < 0: "
            f"sqrt(wᵀΣw)={port_sigma:.6g} exceeds Σ|wᵢ|σᵢ={weighted_sigma:.6g}. "
            "The weights, covariance matrix and per-ticker σ are misaligned."
        )
    return benefit


@dataclass(frozen=True)
class _PortfolioMetrics:
    portfolio_var_95: float
    portfolio_var_99: float
    portfolio_var_95_vcv: float
    portfolio_vol: float
    covariance_matrix: pd.DataFrame
    correlation_matrix: pd.DataFrame
    diversification_benefit: float
    mean_pairwise_corr: float


def _mean_off_diagonal(corr: pd.DataFrame) -> float:
    n = len(corr)
    if n < 2:
        return float("nan")
    upper = corr.to_numpy()[np.triu_indices(n, k=1)]
    return float(np.mean(upper))


def _portfolio_metrics(window: pd.DataFrame, weights: Mapping[str, float]) -> _PortfolioMetrics:
    tickers = list(weights)
    w = np.array([weights[t] for t in tickers], dtype="float64")
    complete = window[tickers].dropna(how="any")

    port_returns = complete.to_numpy() @ w
    cov = complete.cov()
    corr = complete.corr()
    port_sigma = float(np.sqrt(max(w @ cov.loc[tickers, tickers].to_numpy() @ w, 0.0)))

    # σᵢ from each ticker's own column, by name, not from Σ's diagonal, so
    # the alignment check compares two independently built quantities.
    sigma = {t: float(complete[t].std()) for t in tickers}
    vcv_diversification_benefit(weights, cov, sigma)

    # Asset VaRs exactly as AssetRisk.var_95 computes them (own valid rows).
    asset_var_95 = {t: historical_var(window[t], VAR_LEVELS["var_95"]) for t in tickers}
    var_95 = historical_var(port_returns, VAR_LEVELS["var_95"])
    return _PortfolioMetrics(
        portfolio_var_95=var_95,
        portfolio_var_99=historical_var(port_returns, VAR_LEVELS["var_99"]),
        portfolio_var_95_vcv=Z_95 * port_sigma,
        portfolio_vol=port_sigma * float(np.sqrt(TRADING_DAYS_PER_YEAR)),
        covariance_matrix=cov,
        correlation_matrix=corr,
        diversification_benefit=float(sum(weights[t] * asset_var_95[t] for t in tickers))
        - var_95,
        mean_pairwise_corr=_mean_off_diagonal(corr),
    )


def portfolio_risk(
    returns: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    lookback_days: int,
    direction_lag_days: int,
) -> PortfolioRisk:
    """`PortfolioRisk` for the holdings in ``weights``, over the last ``lookback_days`` rows.

    ``returns`` may hold context tickers too; only the ``weights`` keys are
    read. Weights are used as given, never renormalized. ``change`` compares
    with the window ending ``direction_lag_days`` rows earlier.
    """
    if lookback_days < 1 or direction_lag_days < 1:
        raise ValueError("lookback_days and direction_lag_days must be positive")
    missing = [t for t in weights if t not in returns.columns]
    if missing:
        raise KeyError(f"holdings missing from returns: {missing}")
    holdings = returns[list(weights)]

    now = _portfolio_metrics(lookback_window(holdings, lookback_days), weights)
    prior = _portfolio_metrics(
        lookback_window(holdings, lookback_days, lag=direction_lag_days), weights
    )
    if now.diversification_benefit < 0:
        logger.warning(
            "historical diversification benefit is negative (%.4f): historical VaR "
            "is not subadditive, so this can happen on correct code",
            now.diversification_benefit,
        )
    return PortfolioRisk(
        weights=dict(weights),
        portfolio_var_95=now.portfolio_var_95,
        portfolio_var_99=now.portfolio_var_99,
        portfolio_var_95_vcv=now.portfolio_var_95_vcv,
        vcv_divergence=now.portfolio_var_95 - now.portfolio_var_95_vcv,
        portfolio_vol=now.portfolio_vol,
        correlation_matrix=now.correlation_matrix,
        covariance_matrix=now.covariance_matrix,
        diversification_benefit=now.diversification_benefit,
        mean_pairwise_corr=now.mean_pairwise_corr,
        change={k: getattr(now, k) - getattr(prior, k) for k in PORTFOLIO_CHANGE_KEYS},
    )


# --------------------------------------------------------------------------
# Snapshot
# --------------------------------------------------------------------------


def compute_snapshot(
    returns: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    as_of: dt.date,
    lookback_days: int,
    direction_lag_days: int,
) -> RiskSnapshot:
    """The full `RiskSnapshot`: per-asset risk plus portfolio risk, holdings only.

    ``weights`` defines the holdings and their order; context tickers in
    ``returns`` are ignored. ``as_of`` is the run's date (``panel.as_of``).
    """
    kw = {"lookback_days": lookback_days, "direction_lag_days": direction_lag_days}
    return RiskSnapshot(
        as_of=as_of,
        per_asset=compute_asset_risks(returns, list(weights), **kw),
        portfolio=portfolio_risk(returns, weights, **kw),
    )
