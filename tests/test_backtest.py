"""T2.4: VaR backtest, Kupiec and Christoffersen (Design §10.3)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from riskpilot.core.backtest import (
    backtest,
    breaches,
    christoffersen,
    evaluate_breaches,
    kupiec,
    rolling_var,
    run_backtests,
)

WINDOW = 250
LOOKBACK = 504
N = WINDOW + LOOKBACK
CONF = 0.95
THRESHOLDS = dict(
    kupiec_alpha=0.05,
    christoffersen_alpha=0.05,
    min_breaches_for_conclusive=5,
    low_power_breach_threshold=25,
)


def series(values) -> pd.Series:
    values = np.asarray(values, dtype="float64")
    return pd.Series(values, index=pd.bdate_range("2021-01-01", periods=len(values)))


def spaced(n: int, x: int) -> np.ndarray:
    """``x`` breaches spread evenly over ``n`` days (no clustering)."""
    b = np.zeros(n, dtype=bool)
    b[np.linspace(0, n - 1, x).round().astype(int)] = True
    assert b.sum() == x
    return b


def evaluate(b, **kw):
    return evaluate_breaches("X", b, confidence=CONF, **{**THRESHOLDS, **kw})


# --------------------------------------------------------------------------
# Named tests (tasks.md T2.4, design §15)
# --------------------------------------------------------------------------


def test_backtest_no_lookahead():
    r = series(np.random.default_rng(0).normal(0, 0.01, N))
    var = rolling_var(r, window=WINDOW, confidence=CONF)

    # Each estimate equals the percentile of the WINDOW rows strictly before t.
    for t in (WINDOW, WINDOW + 1, 400, N - 1):
        expected = -np.percentile(r.iloc[t - WINDOW : t], 5)
        assert var.loc[r.index[t]] == pytest.approx(expected)

    # Alter day t and everything after it: VaR at t (and before) can't move.
    t = 500
    altered = r.copy()
    altered.iloc[t:] = np.random.default_rng(1).normal(0, 0.2, N - t)  # wild future
    altered.iloc[t] = -0.5  # lands in the 5% tail of every later window
    var_altered = rolling_var(altered, window=WINDOW, confidence=CONF)
    pd.testing.assert_series_equal(var.iloc[: t - WINDOW + 1], var_altered.iloc[: t - WINDOW + 1])
    # ...while day t+1's estimate, which may read day t, does change.
    assert var.loc[r.index[t + 1]] != var_altered.loc[r.index[t + 1]]


def test_backtest_test_period_spans_lookback():
    r = series(np.random.default_rng(2).normal(0, 0.01, N))
    result = backtest("X", r, window=WINDOW, lookback_days=LOOKBACK, confidence=CONF, **THRESHOLDS)

    assert result.n_days == LOOKBACK
    assert result.expected_breaches == pytest.approx(LOOKBACK * 0.05)  # ~25
    # The first test day's estimation window is exactly the warm-up rows.
    var = rolling_var(r, window=WINDOW, confidence=CONF, lookback_days=LOOKBACK)
    assert var.index[0] == r.index[WINDOW]
    assert var.iloc[0] == pytest.approx(-np.percentile(r.iloc[:WINDOW], 5))


def test_kupiec_well_calibrated():
    result = evaluate(spaced(500, 25))  # exactly 5%
    assert result.status == "calibrated"
    assert result.lr_uc == pytest.approx(0, abs=1e-9)
    assert result.p_value_uc > 0.05
    assert result.independent
    assert not result.low_power_warning  # 25 is not < 25


def test_kupiec_miscalibrated():
    result = evaluate(spaced(500, 100))  # 20%
    assert result.status == "miscalibrated"
    assert result.p_value_uc < 1e-6
    assert result.breach_rate == pytest.approx(0.2)


def test_kupiec_low_sample_inconclusive():
    result = evaluate(spaced(500, 3))
    assert result.status == "inconclusive"
    assert result.low_power_warning
    # Few test days is inconclusive too, however many breaches.
    assert evaluate(spaced(200, 60)).status == "inconclusive"


def test_kupiec_zero_breaches():
    result = evaluate(np.zeros(500, dtype=bool))
    assert result.status == "inconclusive"
    assert math.isfinite(result.lr_uc) and math.isfinite(result.p_value_uc)
    assert result.lr_uc == pytest.approx(-2 * 500 * math.log(0.95))
    assert "zero breaches" in result.note


def test_kupiec_all_breaches_miscalibrated():
    result = evaluate(np.ones(500, dtype=bool))
    assert result.status == "miscalibrated"
    assert math.isfinite(result.lr_uc)
    assert result.lr_uc == pytest.approx(-2 * 500 * math.log(0.05))
    assert "every test day breached" in result.note


def test_christoffersen_no_transitions():
    for b in (np.zeros(500, dtype=bool), np.ones(500, dtype=bool)):
        result = evaluate(b)
        assert result.lr_ind == 0
        assert result.independent is True
        assert "no transitions" in result.note

    # A single breach on the last day: no breach day is followed by a test day.
    last_only = np.zeros(500, dtype=bool)
    last_only[-1] = True
    c = christoffersen(last_only, 0.05)
    assert c.lr_ind == 0 and c.independent and c.note


def test_christoffersen_detects_clustering():
    # 25 breaches in 500 days (exactly the 5% rate), all in one run.
    clustered = np.zeros(500, dtype=bool)
    clustered[200:225] = True
    result = evaluate(clustered)

    assert result.p_value_uc > 0.05  # Kupiec passes: the rate is perfect...
    assert not result.independent  # ...but the breaches are clustered
    assert result.p_value_ind < 1e-6
    assert result.status == "miscalibrated"
    # The same count spread out passes both: the tests are complementary.
    assert evaluate(spaced(500, 25)).status == "calibrated"


# --------------------------------------------------------------------------
# Supporting tests
# --------------------------------------------------------------------------


def test_kupiec_matches_closed_form():
    n, x, p = 500, 40, 0.05
    pi = x / n
    lr = -2 * (
        (n - x) * math.log(1 - p) + x * math.log(p) - (n - x) * math.log(1 - pi) - x * math.log(pi)
    )
    k = kupiec(n, x, p)
    assert k.lr_uc == pytest.approx(lr)  # ≈ 8.07
    # χ²(1) survival function in closed form, independent of scipy.
    assert k.p_value == pytest.approx(math.erfc(math.sqrt(lr / 2)))


def test_christoffersen_transition_counts():
    b = np.array([0, 1, 1, 0, 0, 1, 0], dtype=bool)
    c = christoffersen(b, 0.05)
    assert (c.n_00, c.n_01, c.n_10, c.n_11) == (1, 2, 2, 1)


def test_breach_is_loss_beyond_var():
    r = series([-0.03, -0.01, 0.02])
    var = series([0.02, 0.02, 0.02])
    assert list(breaches(r, var)) == [True, False, False]


def test_gaps_skip_test_days():
    values = np.random.default_rng(3).normal(0, 0.01, N)
    values[600] = np.nan
    result = backtest("X", series(values), window=WINDOW, lookback_days=LOOKBACK,
                      confidence=CONF, **THRESHOLDS)  # fmt: skip
    assert result.n_days == LOOKBACK - 1


def test_iid_normal_backtest_is_not_miscalibrated():
    # Out-of-sample historical VaR on iid data should rarely be rejected.
    statuses = [
        backtest("X", series(np.random.default_rng(s).normal(0, 0.01, N)), window=WINDOW,
                 lookback_days=LOOKBACK, confidence=CONF, **THRESHOLDS).status
        for s in range(20)
    ]  # fmt: skip
    assert statuses.count("miscalibrated") <= 3


def test_volatility_regime_shift_is_caught():
    # Calm warm-up, then volatility triples: the trailing VaR lags and breaches pile up.
    rng = np.random.default_rng(4)
    r = series(np.concatenate([rng.normal(0, 0.01, WINDOW + 200), rng.normal(0, 0.03, 304)]))
    result = backtest("X", r, window=WINDOW, lookback_days=LOOKBACK, confidence=CONF, **THRESHOLDS)
    assert result.status == "miscalibrated"
    assert result.n_breaches > 1.5 * result.expected_breaches


def test_run_backtests_holdings_only():
    rng = np.random.default_rng(5)
    returns = pd.DataFrame(
        {t: rng.normal(0, 0.01, N) for t in ("AAPL", "MSFT", "SPY")},
        index=pd.bdate_range("2021-01-01", periods=N),
    )
    params = dict(window=WINDOW, lookback_days=LOOKBACK, confidence=CONF, **THRESHOLDS)
    out = run_backtests(returns, ["MSFT", "AAPL"], **params)
    assert list(out) == ["MSFT", "AAPL"]
    with pytest.raises(KeyError, match="NVDA"):
        run_backtests(returns, ["NVDA"], **params)


def test_backtest_records_breach_dates():
    r = series(np.random.default_rng(3).normal(0, 0.01, N))
    res = backtest("X", r, window=WINDOW, lookback_days=LOOKBACK, confidence=CONF, **THRESHOLDS)

    flags = breaches(r, rolling_var(r, window=WINDOW, confidence=CONF, lookback_days=LOOKBACK))
    assert len(res.breach_dates) == res.n_breaches > 0
    assert res.breach_dates == [d.date() for d in flags.index[flags.to_numpy()]]
    # A bare array has no dates to record.
    assert evaluate(spaced(300, 15)).breach_dates == []
