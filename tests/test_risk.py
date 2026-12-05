"""T2.1: single-asset risk metrics (Design §10.2)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from riskpilot.core.risk import (
    annualized_vol,
    asset_risk,
    check_metric_config,
    compute_asset_risks,
    excess_kurtosis,
    historical_var,
    lookback_window,
)

LOOKBACK = 504
WARMUP = 250
LAG = 20


def series(values, start="2020-01-01") -> pd.Series:
    values = np.asarray(values, dtype="float64")
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values), name="date"))


def normal_returns(seed: int, n: int = WARMUP + LOOKBACK, sigma: float = 0.01) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, sigma, n)


# --------------------------------------------------------------------------
# Named tests (tasks.md T2.1, design §15)
# --------------------------------------------------------------------------


def test_var_known_series():
    # -10%, -9%, ..., +10%: 21 values. Linear interpolation by hand:
    #   5th pct: position 0.05 * 20 = 1.0 → the 2nd smallest, -9%
    #   1st pct: position 0.01 * 20 = 0.2 → -10% + 0.2 * 1% = -9.8%
    values = np.arange(-10, 11) / 100
    shuffled = np.random.default_rng(0).permutation(values)  # order mustn't matter

    assert historical_var(shuffled, 0.95) == pytest.approx(0.09)
    assert historical_var(shuffled, 0.99) == pytest.approx(0.098)

    # Through asset_risk, with 250 warm-up rows of crashes in front: those rows
    # sit outside the lookback window and must not move the figure.
    full = series(np.concatenate([np.full(WARMUP, -0.5), shuffled]))
    risk = asset_risk("X", full, lookback_days=len(values), direction_lag_days=LAG)
    assert risk.var_95 == pytest.approx(0.09)
    assert risk.var_99 == pytest.approx(0.098)
    assert risk.n_observations == len(values)


def test_var_sign():
    # Mostly losing days: VaR is a positive loss magnitude, never negative.
    r = normal_returns(1, sigma=0.02) - 0.005
    risk = asset_risk("X", series(r), lookback_days=LOOKBACK, direction_lag_days=LAG)

    assert risk.var_95 > 0
    assert risk.var_99 > risk.var_95  # deeper tail, bigger loss
    window = r[-LOOKBACK:]
    assert risk.var_95 == pytest.approx(-np.percentile(window, 5))
    # A sign-flip bug would report the 95th percentile of gains instead.
    assert risk.var_95 != pytest.approx(np.percentile(window, 95))


def test_snapshot_change_matches_recompute():
    # Calm history, then a volatility spike in the last 20 days so every
    # change is clearly non-zero.
    r = normal_returns(2)
    r[-LAG:] *= 4
    full = series(r)

    now = asset_risk("X", full, lookback_days=LOOKBACK, direction_lag_days=LAG)
    # "as_of − direction_lag_days" = the same series with its last LAG rows cut.
    before = asset_risk("X", full.iloc[:-LAG], lookback_days=LOOKBACK, direction_lag_days=LAG)

    assert set(now.change) == {"vol_20d", "vol_60d", "var_95", "var_99"}
    for metric in now.change:
        assert now.change[metric] == pytest.approx(
            getattr(now, metric) - getattr(before, metric)
        ), metric
    assert now.change["vol_20d"] > 0  # the spike reads as "rose"


# --------------------------------------------------------------------------
# Supporting tests
# --------------------------------------------------------------------------


def test_metrics_use_only_lookback_window():
    # Warm-up rows are a crash; the lookback window is calm. The snapshot must
    # equal one computed on the lookback rows alone.
    calm = normal_returns(3, n=LOOKBACK)
    full = series(np.concatenate([normal_returns(4, n=WARMUP, sigma=0.2), calm]))

    risk = asset_risk("X", full, lookback_days=LOOKBACK, direction_lag_days=LAG)

    assert risk.n_observations == LOOKBACK
    assert risk.var_95 == pytest.approx(historical_var(calm, 0.95))
    assert risk.var_99 == pytest.approx(historical_var(calm, 0.99))
    assert risk.excess_kurtosis == pytest.approx(pd.Series(calm).kurt())
    assert risk.latest_return == pytest.approx(calm[-1])


def test_change_window_is_lagged_lookback():
    full = series(normal_returns(5))
    prior = lookback_window(full, LOOKBACK, lag=LAG)
    # Same length as the current window, ending LAG rows earlier, so it
    # reaches LAG rows into the warm-up.
    assert len(prior) == LOOKBACK
    assert prior.index[-1] == full.index[-1 - LAG]
    assert prior.index[0] == full.index[WARMUP - LAG]


def test_portfolio_tickers_only():
    cols = {t: normal_returns(i) for i, t in enumerate(["AAPL", "MSFT", "SPY", "XLK", "GOOGL"])}
    returns = pd.DataFrame(cols, index=pd.bdate_range("2020-01-01", periods=WARMUP + LOOKBACK))

    snap = compute_asset_risks(
        returns, ["MSFT", "AAPL"], lookback_days=LOOKBACK, direction_lag_days=LAG
    )

    assert list(snap) == ["MSFT", "AAPL"]  # portfolio order, no context tickers
    assert snap["AAPL"].ticker == "AAPL"
    with pytest.raises(KeyError, match="NVDA"):
        compute_asset_risks(returns, ["AAPL", "NVDA"], lookback_days=LOOKBACK, direction_lag_days=LAG)


def test_annualized_vol_known_series():
    # Alternating ±1%: sample std over 20 points is 0.01 * sqrt(20/19).
    r = series(np.tile([0.01, -0.01], 40))
    expected = 0.01 * math.sqrt(20 / 19) * math.sqrt(252)
    assert annualized_vol(r, 20) == pytest.approx(expected)
    assert math.isnan(annualized_vol(r.iloc[:19], 20))


def test_gaps_are_dropped_not_filled():
    r = normal_returns(6, n=LOOKBACK)
    with_gap = r.copy()
    with_gap[100:103] = np.nan
    risk = asset_risk("X", series(with_gap), lookback_days=LOOKBACK, direction_lag_days=LAG)

    assert risk.n_observations == LOOKBACK - 3
    assert risk.var_95 == pytest.approx(historical_var(np.delete(r, [100, 101, 102]), 0.95))


def test_excess_kurtosis_near_zero_for_normal_and_high_for_fat_tails():
    rng = np.random.default_rng(7)
    assert abs(excess_kurtosis(pd.Series(rng.normal(size=20_000)))) < 0.2
    assert excess_kurtosis(pd.Series(rng.standard_t(3, size=20_000))) > 3


def test_check_metric_config():
    check_metric_config([0.95, 0.99], [20, 60])
    with pytest.raises(ValueError, match="var_confidence"):
        check_metric_config([0.95, 0.975], [20, 60])
