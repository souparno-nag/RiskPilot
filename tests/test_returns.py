"""T1.3: log returns from adjusted close over the full universe (Design §10.1)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from riskpilot.core.returns import (
    InsufficientHistoryError,
    compute_returns,
    log_returns,
    observation_counts,
    short_holdings,
)
from riskpilot.models import MarketPanel

MIN_OBS = 250
N = 300  # price rows → 299 returns


def make_panel(prices: dict[str, np.ndarray], holdings, unavailable=None) -> MarketPanel:
    idx = pd.bdate_range("2019-01-01", periods=N, name="date")
    adj = pd.DataFrame(prices, index=idx)
    vol = pd.DataFrame({t: np.full(N, 1e6) for t in prices}, index=idx)
    return MarketPanel(
        adj_close=adj,
        volume=vol,
        portfolio_tickers=list(holdings),
        context_tickers=[t for t in prices if t not in holdings],
        as_of=idx[-1].date(),
        fetched_at=dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc),
        last_data_date=idx[-1].date(),
        unavailable=dict(unavailable or {}),
    )


def walk(seed: int, n: int = N) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))


def short_history(seed: int, valid: int) -> np.ndarray:
    """A series with only `valid` priced days at the end (a recent listing)."""
    p = walk(seed)
    p[: N - valid] = np.nan
    return p


# --------------------------------------------------------------------------
# The named test
# --------------------------------------------------------------------------


def test_dividend_and_split_do_not_produce_return_spike():
    """A 2:1 split and a $2 dividend are visible in raw close but not in returns."""
    rng = np.random.default_rng(7)
    true_returns = rng.normal(0, 0.005, N - 1)  # calm stock: |r| well under 3%
    total = 200 * np.exp(np.concatenate([[0.0], np.cumsum(true_returns)]))

    split_day, div_day, dividend = 120, 220, 2.0
    raw = total.copy()
    raw[split_day:] /= 2  # 2:1 split: raw close halves overnight
    # Ex-dividend: the price drops by the payout, i.e. by D / P(cum-div).
    div_factor = 1 - dividend / raw[div_day - 1]
    raw[div_day:] *= div_factor

    # Back-adjust the way the data source does: scale history before each event.
    adj = raw.copy()
    adj[:div_day] *= div_factor
    adj[:split_day] /= 2

    # Sanity: the raw series really does contain the fake moves.
    raw_r = np.log(raw[1:] / raw[:-1])
    assert raw_r[split_day - 1] < -0.6  # ≈ ln(0.5)
    assert raw_r[div_day - 1] < -0.02  # a ~2% payout, 4σ for this stock

    panel = make_panel({"AAPL": adj, "SPY": walk(1)}, holdings=["AAPL"])
    r = compute_returns(panel, MIN_OBS).returns["AAPL"]

    assert r.abs().max() < 0.03
    assert abs(r.iloc[split_day - 1]) < 0.03
    assert abs(r.iloc[div_day - 1]) < 0.03
    # Adjusted log returns are exactly the true total-return series.
    np.testing.assert_allclose(r.to_numpy(), true_returns, atol=1e-12)


# --------------------------------------------------------------------------
# Supporting tests
# --------------------------------------------------------------------------


def test_log_returns_known_values():
    adj = pd.DataFrame(
        {"A": [100.0, 110.0, 99.0]}, index=pd.bdate_range("2020-01-01", periods=3)
    )
    r = log_returns(adj)
    assert len(r) == 2  # first NaN row dropped
    np.testing.assert_allclose(r["A"], [np.log(1.1), np.log(0.9)])
    assert r.index[0] == adj.index[1]


def test_returns_cover_full_universe():
    tickers = ["AAPL", "MSFT", "SPY", "XLK", "GOOGL"]
    panel = make_panel({t: walk(i) for i, t in enumerate(tickers)}, holdings=["AAPL", "MSFT"])
    res = compute_returns(panel, MIN_OBS)

    assert list(res.returns.columns) == tickers
    assert len(res.returns) == N - 1
    assert res.returns.notna().all().all()
    assert res.dropped == {}
    assert res.panel is panel


def test_short_context_ticker_dropped_and_recorded():
    panel = make_panel(
        {"AAPL": walk(0), "SPY": walk(1), "NEWPEER": short_history(2, valid=100)},
        holdings=["AAPL"],
        unavailable={"GOOGL": "no data returned by the data source"},
    )
    res = compute_returns(panel, MIN_OBS)

    assert list(res.returns.columns) == ["AAPL", "SPY"]
    assert set(res.dropped) == {"NEWPEER"}
    assert "99 valid return observations" in res.dropped["NEWPEER"]
    # Recorded in the panel, alongside what the adapter already reported.
    assert set(res.panel.unavailable) == {"GOOGL", "NEWPEER"}
    assert "NEWPEER" not in res.panel.adj_close.columns
    assert "NEWPEER" not in res.panel.volume.columns
    # The input panel is untouched (core is pure).
    assert "NEWPEER" in panel.adj_close.columns
    assert "NEWPEER" not in panel.unavailable


def test_context_ticker_at_exactly_min_observations_is_kept():
    panel = make_panel(
        {"AAPL": walk(0), "PEER": short_history(1, valid=MIN_OBS + 1)}, holdings=["AAPL"]
    )
    res = compute_returns(panel, MIN_OBS)
    assert observation_counts(res.returns)["PEER"] == MIN_OBS
    assert res.dropped == {}


def test_short_holding_aborts_with_clear_error():
    panel = make_panel(
        {"AAPL": walk(0), "NVDA": short_history(1, valid=121), "SPY": walk(2)},
        holdings=["AAPL", "NVDA"],
    )
    with pytest.raises(InsufficientHistoryError) as exc:
        compute_returns(panel, MIN_OBS)

    assert exc.value.short == {"NVDA": 120}
    msg = str(exc.value)
    assert "NVDA" in msg and "120" in msg and "min_observations=250" in msg
    assert "never renormalized" in msg


def test_missing_holding_aborts_and_every_short_holding_is_named():
    panel = make_panel(
        {"AAPL": short_history(0, valid=50), "SPY": walk(1)},
        holdings=["AAPL", "JPM"],  # JPM absent from the panel entirely
        unavailable={"JPM": "no data returned by the data source"},
    )
    with pytest.raises(InsufficientHistoryError) as exc:
        compute_returns(panel, MIN_OBS)

    assert exc.value.short == {"AAPL": 49, "JPM": 0}
    assert "no data returned by the data source" in str(exc.value)
    assert short_holdings(panel, MIN_OBS) == {"AAPL": 49, "JPM": 0}


def test_gaps_are_not_filled_with_zero_returns():
    p = walk(0)
    p[150] = np.nan
    panel = make_panel({"AAPL": p}, holdings=["AAPL"])
    r = compute_returns(panel, MIN_OBS).returns["AAPL"]
    # Both returns touching the missing price are NaN, not 0.
    assert r.iloc[149:151].isna().all()
    assert (r.dropna() != 0).all()


def test_nonpositive_price_becomes_nan_not_inf():
    p = walk(0)
    p[200] = 0.0
    panel = make_panel({"AAPL": p}, holdings=["AAPL"])
    r = compute_returns(panel, MIN_OBS).returns["AAPL"]
    assert np.isfinite(r.dropna()).all()
    assert r.iloc[199:201].isna().all()
