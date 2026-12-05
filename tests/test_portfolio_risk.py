"""T2.3: portfolio risk and the assembled RiskSnapshot (Design §10.2)."""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd
import pytest

from riskpilot.core.risk import (
    PortfolioAlignmentError,
    Z_95,
    compute_asset_risks,
    compute_snapshot,
    historical_var,
    portfolio_risk,
    vcv_diversification_benefit,
)

LOOKBACK = 504
WARMUP = 250
LAG = 20
N = WARMUP + LOOKBACK
WEIGHTS = {"A": 0.5, "B": 0.3, "C": 0.2}


def frame(data: dict[str, np.ndarray]) -> pd.DataFrame:
    n = len(next(iter(data.values())))
    return pd.DataFrame(data, index=pd.bdate_range("2021-01-01", periods=n, name="date"))


def correlated_normals(seed: int, sigmas, rho: float, n: int = N) -> np.ndarray:
    sigmas = np.asarray(sigmas)
    corr = np.full((len(sigmas), len(sigmas)), rho)
    np.fill_diagonal(corr, 1.0)
    cov = corr * np.outer(sigmas, sigmas)
    return np.random.default_rng(seed).multivariate_normal(np.zeros(len(sigmas)), cov, n)


def normal_frame(seed: int, rho: float = 0.3, n: int = N) -> pd.DataFrame:
    x = correlated_normals(seed, [0.01, 0.015, 0.02], rho, n)
    return frame({"A": x[:, 0], "B": x[:, 1], "C": x[:, 2]})


def crash_frame(seed: int, n: int = N) -> pd.DataFrame:
    """Fat-tailed, negatively skewed: 10% of days are a shared ~5% sell-off.

    The rate sits above the 5% tail so the VaR95 quantile lands inside the
    crash cluster on every seed (a 6% rate is too close to the edge: var-cov
    read lower on only ~82% of seeds).
    """
    rng = np.random.default_rng(seed)
    base = correlated_normals(seed, [0.01, 0.012, 0.015], 0.3, n) + 0.001
    crash = rng.random(n) < 0.10
    base[crash] += rng.normal(-0.05, 0.01, (crash.sum(), 1))
    return frame({"A": base[:, 0], "B": base[:, 1], "C": base[:, 2]})


def run(returns: pd.DataFrame, weights=WEIGHTS):
    return portfolio_risk(returns, weights, lookback_days=LOOKBACK, direction_lag_days=LAG)


def weighted_asset_var(returns: pd.DataFrame, weights=WEIGHTS) -> float:
    return sum(w * historical_var(returns[t].iloc[-LOOKBACK:], 0.95) for t, w in weights.items())


# --------------------------------------------------------------------------
# Named tests (tasks.md T2.3, design §15)
# --------------------------------------------------------------------------


def test_portfolio_var_diversification():
    returns = normal_frame(1, rho=0.2)
    p = run(returns)

    assert p.portfolio_var_95 < weighted_asset_var(returns)
    assert p.diversification_benefit == pytest.approx(
        weighted_asset_var(returns) - p.portfolio_var_95
    )
    assert p.diversification_benefit > 0  # safe here: ρ = 0.2, normal data


def test_portfolio_var_perfect_correlation():
    # ρ = 1: every asset is a positive multiple of one series.
    x = np.random.default_rng(2).normal(0, 0.01, N)
    returns = frame({"A": x, "B": 2 * x, "C": 0.5 * x})
    p = run(returns)

    # Percentiles are positively homogeneous, so the two figures coincide.
    assert p.portfolio_var_95 == pytest.approx(weighted_asset_var(returns))
    assert p.diversification_benefit == pytest.approx(0, abs=1e-12)
    assert p.mean_pairwise_corr == pytest.approx(1.0)


def test_portfolio_var_method_consistency():
    # Normal data: historical simulation ≈ variance-covariance.
    for seed in range(3, 8):
        p = run(normal_frame(seed))
        assert p.portfolio_var_95_vcv == pytest.approx(p.portfolio_var_95, rel=0.15), seed

    # Crash-prone fat tails: var-cov reads lower, divergence clearly positive.
    for seed in range(8, 13):
        p = run(crash_frame(seed))
        assert p.portfolio_var_95_vcv < p.portfolio_var_95, seed
        assert p.vcv_divergence == pytest.approx(p.portfolio_var_95 - p.portfolio_var_95_vcv)
        assert p.vcv_divergence > 0.2 * p.portfolio_var_95, seed


def test_vcv_diversification_nonnegative():
    # Hand-built 2-asset case from §15: σ 1% vs 4%, weights 0.9/0.1, ρ 0.5.
    sigma = {"A": 0.01, "B": 0.04}
    weights = {"A": 0.9, "B": 0.1}
    cov_ab = 0.5 * 0.01 * 0.04
    cov = pd.DataFrame(
        [[0.01**2, cov_ab], [cov_ab, 0.04**2]], index=["A", "B"], columns=["A", "B"]
    )
    # Σ|wσ| = 0.9·0.01 + 0.1·0.04 = 0.013
    # wᵀΣw = 0.81e-4 + 0.16e-4 + 2·0.9·0.1·2e-4 = 1.33e-4 → sqrt ≈ 0.011533
    expected = Z_95 * (0.013 - np.sqrt(1.33e-4))
    assert vcv_diversification_benefit(weights, cov, sigma) == pytest.approx(expected)
    assert expected > 0

    # Σ's values swapped while the labels stay put: A now carries B's variance.
    swapped = pd.DataFrame(cov.to_numpy()[::-1, ::-1], index=cov.index, columns=cov.columns)
    with pytest.raises(PortfolioAlignmentError, match="misaligned"):
        vcv_diversification_benefit(weights, swapped, sigma)

    # On correctly aligned real computations it never trips (portfolio_risk
    # runs the check on every window).
    for seed in range(10, 15):
        run(normal_frame(seed, rho=0.6))
        run(crash_frame(seed))


def test_context_ticker_excluded_from_portfolio_math():
    holdings = normal_frame(16)
    rng = np.random.default_rng(17)
    with_context = holdings.assign(
        SPY=rng.normal(0, 0.01, N), XLK=rng.normal(0, 0.5, N)  # wild context series
    )

    alone, mixed = run(holdings), run(with_context)

    assert list(mixed.covariance_matrix.index) == list(WEIGHTS)
    assert list(mixed.correlation_matrix.columns) == list(WEIGHTS)
    for field in ("portfolio_var_95", "portfolio_var_99", "portfolio_var_95_vcv", "portfolio_vol",
                  "diversification_benefit", "mean_pairwise_corr"):  # fmt: skip
        assert getattr(mixed, field) == getattr(alone, field), field
    pd.testing.assert_frame_equal(mixed.covariance_matrix, alone.covariance_matrix)

    snap = compute_snapshot(
        with_context, WEIGHTS, as_of=dt.date(2023, 11, 21), lookback_days=LOOKBACK,
        direction_lag_days=LAG,
    )  # fmt: skip
    assert list(snap.per_asset) == list(WEIGHTS)


# --------------------------------------------------------------------------
# Supporting tests
# --------------------------------------------------------------------------


def test_portfolio_change_matches_recompute():
    returns = normal_frame(18)
    returns.iloc[-LAG:] *= 3  # a late volatility spike, so changes are non-zero
    now = run(returns)
    before = run(returns.iloc[:-LAG])

    assert set(now.change) == {
        "portfolio_var_95", "portfolio_vol", "diversification_benefit", "mean_pairwise_corr",
    }  # fmt: skip
    for k, v in now.change.items():
        assert v == pytest.approx(getattr(now, k) - getattr(before, k)), k
    assert now.change["portfolio_vol"] > 0


def test_portfolio_uses_lookback_window_only():
    calm = normal_frame(19, n=LOOKBACK)
    storm = normal_frame(20, n=WARMUP) * 20
    full = pd.concat([storm, calm]).set_axis(pd.bdate_range("2021-01-01", periods=N))

    p_full = run(full)
    p_calm = portfolio_risk(calm, WEIGHTS, lookback_days=LOOKBACK, direction_lag_days=LAG)
    assert p_full.portfolio_var_95 == pytest.approx(p_calm.portfolio_var_95)
    assert p_full.portfolio_var_95_vcv == pytest.approx(p_calm.portfolio_var_95_vcv)
    np.testing.assert_allclose(p_full.covariance_matrix, p_calm.covariance_matrix)


def test_negative_historical_benefit_warns_not_raises(caplog):
    # Non-subadditivity: each asset loses 10% on 4% of days (below the 5% tail,
    # so its own VaR95 shows no loss), on different days. Together, 8% of days
    # are losses and the portfolio's VaR95 is a real loss.
    n = 100
    a = np.full(n, 0.001)
    b = np.full(n, 0.001)
    a[:4] = -0.10
    b[4:8] = -0.10
    returns = frame({"A": a, "B": b})
    weights = {"A": 0.5, "B": 0.5}

    with caplog.at_level(logging.WARNING, logger="riskpilot.core.risk"):
        p = portfolio_risk(returns, weights, lookback_days=n, direction_lag_days=LAG)

    assert p.diversification_benefit < 0
    assert "not subadditive" in caplog.text


def test_gaps_use_complete_case_days():
    returns = normal_frame(21)
    returns.iloc[-100:-97, 1] = np.nan  # B missing for three days
    p = run(returns)

    complete = returns.iloc[-LOOKBACK:].dropna()
    w = np.array(list(WEIGHTS.values()))
    assert p.portfolio_var_95 == pytest.approx(historical_var(complete.to_numpy() @ w, 0.95))
    assert not p.covariance_matrix.isna().any().any()
    assert np.linalg.eigvalsh(p.covariance_matrix.to_numpy()).min() > -1e-15  # PSD


def test_weights_are_used_as_given():
    returns = normal_frame(22)
    p = run(returns)
    assert p.weights == WEIGHTS
    w = np.array(list(WEIGHTS.values()))
    cov = returns.iloc[-LOOKBACK:].cov().to_numpy()
    assert p.portfolio_var_95_vcv == pytest.approx(Z_95 * np.sqrt(w @ cov @ w))
    assert p.portfolio_vol == pytest.approx(np.sqrt(w @ cov @ w) * np.sqrt(252))


def test_compute_snapshot_assembles_consistent_parts():
    returns = normal_frame(23).assign(SPY=np.random.default_rng(24).normal(0, 0.01, N))
    as_of = dt.date(2023, 11, 21)
    snap = compute_snapshot(
        returns, WEIGHTS, as_of=as_of, lookback_days=LOOKBACK, direction_lag_days=LAG
    )

    assert snap.as_of == as_of
    assert snap.per_asset == compute_asset_risks(
        returns, list(WEIGHTS), lookback_days=LOOKBACK, direction_lag_days=LAG
    )
    assert snap.portfolio.portfolio_var_95 == run(returns).portfolio_var_95
    # The benefit is built from the same VaR figures the snapshot reports, so
    # anyone (the writer, the guardrail) can reproduce it from the snapshot.
    assert snap.portfolio.diversification_benefit == pytest.approx(
        sum(w * snap.per_asset[t].var_95 for t, w in WEIGHTS.items())
        - snap.portfolio.portfolio_var_95
    )


def test_symmetric_fat_tails_do_not_make_vcv_read_lower_at_95():
    # Documents a §10.2 nuance: with the same variance, a symmetric fat-tailed
    # distribution has a *smaller* 5% quantile than the normal, so var-cov at
    # 95% reads higher. The understatement shows up with crash-type skew
    # (above) or deeper in the tail (99%), not at 95% on symmetric tails.
    x = np.random.default_rng(25).standard_t(3, size=(N, 3)) * 0.01
    p = run(frame({"A": x[:, 0], "B": x[:, 1], "C": x[:, 2]}))
    assert p.portfolio_var_95_vcv > p.portfolio_var_95
