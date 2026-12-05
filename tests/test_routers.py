"""T3.1: deterministic routers (Design §11.1, §11.2). Offline, no LLM."""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from functools import partial

import numpy as np
import pandas as pd
import pytest
from langgraph.graph import END, START, StateGraph

from riskpilot.adapters.config_loader import load_config
from riskpilot.graph.nodes import abort_run
from riskpilot.graph.routers import (
    FROZEN_FEED_DAYS,
    anomaly_method_router,
    data_quality_router,
    frozen_holdings,
)
from riskpilot.graph.state import RiskPilotState
from riskpilot.models import AssetRisk, BacktestResult, MarketPanel, RiskSnapshot

AS_OF = dt.date(2026, 11, 27)  # a Friday


@pytest.fixture(scope="module")
def cfg():
    return load_config(benchmark_probe=lambda t: True)


# --------------------------------------------------------------------------
# Panel helpers
# --------------------------------------------------------------------------


def make_panel(
    cfg,
    *,
    as_of=AS_OF,
    n_rows=755,
    drop=(),
    ends=None,
    frozen=(),
    unavailable=None,
):
    """A business-day panel for the config's universe ending at ``as_of``.

    ``drop``: tickers left out (as the adapter leaves out failed tickers).
    ``ends``: ticker → its own last data date (NaN after it).
    ``frozen``: tickers whose last FROZEN_FEED_DAYS prices repeat.
    """
    ends = ends or {}
    idx = pd.bdate_range(end=as_of, periods=n_rows, name="date")
    cols = [t for t in cfg.universe if t not in drop]
    adj, vol = {}, {}
    for t in cols:
        rng = np.random.default_rng(sum(map(ord, t)))
        prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n_rows))), index=idx)
        if t in frozen:
            prices.iloc[-FROZEN_FEED_DAYS:] = prices.iloc[-FROZEN_FEED_DAYS - 1]
        if t in ends:
            prices[prices.index > pd.Timestamp(ends[t])] = np.nan
        adj[t] = prices
        vol[t] = pd.Series(1e6, index=idx).where(prices.notna())
    adj_close, volume = pd.DataFrame(adj, index=idx), pd.DataFrame(vol, index=idx)
    holdings = [t for t in cfg.portfolio_tickers if t in adj_close.columns]
    last = min(adj_close[t].last_valid_index() for t in holdings).date() if holdings else as_of
    return MarketPanel(
        adj_close=adj_close,
        volume=volume,
        portfolio_tickers=list(cfg.portfolio_tickers),
        context_tickers=list(cfg.context_tickers),
        as_of=as_of,
        fetched_at=dt.datetime(2026, 11, 27, 22, 0, tzinfo=dt.timezone.utc),
        last_data_date=last,
        unavailable=dict(unavailable or {t: "no data returned by the data source" for t in drop}),
    )


def route(cfg, panel, *, refetch_count=0, as_of=None):
    state = {"panel": panel, "as_of": as_of or (panel.as_of if panel else AS_OF)}
    return data_quality_router({**state, "refetch_count": refetch_count}, cfg)


def run_data_stage(cfg, first, after_refetch):
    """fetch → data_quality_router → {refetch ↺, compute_risk, abort_run → END}.

    Fetch and refetch are stubs serving the given panels; the router and the
    abort node are the real ones. Returns (final state, nodes visited).
    """
    visited = []

    def fetch_data(state):
        visited.append("fetch_data")
        return {"panel": first, "refetch_count": 0}

    def refetch(state):
        visited.append("refetch")
        return {"panel": after_refetch, "refetch_count": state["refetch_count"] + 1}

    def compute_risk(state):
        visited.append("compute_risk")
        return {}

    def abort(state):
        visited.append("abort_run")
        return abort_run(state, cfg)

    g = StateGraph(RiskPilotState)
    g.add_node("fetch_data", fetch_data)
    g.add_node("refetch", refetch)
    g.add_node("compute_risk", compute_risk)
    g.add_node("abort_run", abort)
    g.add_edge(START, "fetch_data")
    paths = {"refetch": "refetch", "proceed": "compute_risk", "abort": "abort_run"}
    router = partial(data_quality_router, cfg=cfg)
    g.add_conditional_edges("fetch_data", router, paths)
    g.add_conditional_edges("refetch", router, paths)
    g.add_edge("compute_risk", END)
    g.add_edge("abort_run", END)

    weights = dict(cfg.portfolio.weights)
    out = g.compile().invoke(
        {"weights": weights, "as_of": first.as_of, "errors": []},
        config={"recursion_limit": 10},
    )
    return out, visited


# --------------------------------------------------------------------------
# data_quality_router: named test (§15)
# --------------------------------------------------------------------------


def test_missing_portfolio_ticker_aborts_run(cfg):
    panel = make_panel(cfg, drop=["XOM"])
    assert route(cfg, panel) == "refetch"
    assert route(cfg, panel, refetch_count=1) == "abort"

    out, visited = run_data_stage(cfg, panel, panel)

    assert visited == ["fetch_data", "refetch", "abort_run"]  # compute_risk never runs
    assert len(out["errors"]) == 1
    error = out["errors"][0]
    assert "XOM" in error
    assert "no data returned by the data source" in error  # the adapter's reason
    assert not any(t in error for t in ("AAPL", "MSFT", "NVDA", "JPM"))
    # Weights never renormalized; nothing computed.
    assert out["weights"] == cfg.portfolio.weights
    assert sum(out["weights"].values()) == pytest.approx(1.0)
    assert "snapshot" not in out


# --------------------------------------------------------------------------
# data_quality_router: supporting tests
# --------------------------------------------------------------------------


def test_clean_panel_proceeds(cfg):
    assert route(cfg, make_panel(cfg)) == "proceed"


def test_refetch_that_recovers_holding_proceeds(cfg):
    out, visited = run_data_stage(cfg, make_panel(cfg, drop=["XOM"]), make_panel(cfg))
    assert visited == ["fetch_data", "refetch", "compute_risk"]
    assert out["errors"] == []


def test_short_holding_aborts_with_row_count(cfg):
    # 200 price rows → 199 returns for NVDA, below min_observations=250.
    n = cfg.thresholds.min_observations
    panel = make_panel(cfg)
    short = panel.adj_close.copy()
    short.iloc[: len(short) - 200, short.columns.get_loc("NVDA")] = np.nan
    panel = dataclasses.replace(panel, adj_close=short)

    assert route(cfg, panel) == "refetch"
    out, visited = run_data_stage(cfg, panel, panel)
    assert visited[-1] == "abort_run"
    assert "holding NVDA: 199 valid return observations" in out["errors"][0]
    assert f"min_observations={n}" in out["errors"][0]


def test_empty_or_absent_panel_refetches_then_aborts(cfg):
    empty = make_panel(cfg, drop=list(cfg.universe))
    empty = dataclasses.replace(
        empty, adj_close=empty.adj_close.iloc[0:0], volume=empty.volume.iloc[0:0]
    )
    assert route(cfg, empty) == "refetch"
    assert route(cfg, empty, refetch_count=1) == "abort"
    assert route(cfg, None) == "refetch"
    assert route(cfg, None, refetch_count=1) == "abort"

    out = abort_run({"panel": None}, cfg)
    assert all(t in out["errors"][0] for t in cfg.portfolio_tickers)


def test_stale_holding_refetches_once_then_proceeds(cfg):
    lag = cfg.thresholds.cache.max_data_lag_business_days
    # JPM's last bar is lag + 1 business days behind as_of → stale.
    stale_end = (pd.Timestamp(AS_OF) - pd.offsets.BDay(lag + 1)).date()
    panel = make_panel(cfg, ends={"JPM": stale_end})
    assert panel.last_data_date == stale_end
    assert route(cfg, panel) == "refetch"
    # Still stale after the single refetch, but present: proceed, not loop.
    assert route(cfg, panel, refetch_count=1) == "proceed"


def test_lag_at_threshold_is_not_stale(cfg):
    lag = cfg.thresholds.cache.max_data_lag_business_days
    end = (pd.Timestamp(AS_OF) - pd.offsets.BDay(lag)).date()
    assert route(cfg, make_panel(cfg, ends={"JPM": end})) == "proceed"


def test_staleness_measured_from_state_as_of(cfg):
    # Historical run: data ending on as_of is fresh however old as_of is.
    as_of = dt.date(2020, 3, 20)
    assert route(cfg, make_panel(cfg, as_of=as_of), as_of=as_of) == "proceed"
    # The same data read against a later as_of is stale.
    later = dt.date(2020, 3, 27)
    assert route(cfg, make_panel(cfg, as_of=as_of), as_of=later) == "refetch"


def test_context_tickers_exempt(cfg):
    lag = cfg.thresholds.cache.max_data_lag_business_days
    old = (pd.Timestamp(AS_OF) - pd.offsets.BDay(lag + 10)).date()
    panel = make_panel(cfg, drop=["GOOGL"], ends={"SPY": old}, frozen=["XLE", "COP"])
    assert "GOOGL" in panel.unavailable
    assert route(cfg, panel) == "proceed"


def test_frozen_holding_refetches(cfg):
    panel = make_panel(cfg, frozen=["MSFT"])
    assert frozen_holdings(panel) == ["MSFT"]
    assert route(cfg, panel) == "refetch"
    assert route(cfg, panel, refetch_count=1) == "proceed"


def test_old_flat_stretch_is_not_a_frozen_feed(cfg):
    # Five equal prices deep in the window, moving again since: history, not a
    # stopped feed, and refetching can't change it.
    panel = make_panel(cfg)
    adj = panel.adj_close.copy()
    adj.iloc[100:110, adj.columns.get_loc("AAPL")] = adj["AAPL"].iloc[99]
    assert route(cfg, dataclasses.replace(panel, adj_close=adj)) == "proceed"


def test_four_equal_prices_are_not_frozen(cfg):
    panel = make_panel(cfg)
    adj = panel.adj_close.copy()
    col = adj.columns.get_loc("AAPL")
    # The last FROZEN_FEED_DAYS - 1 prices equal; the one before them differs.
    adj.iloc[-(FROZEN_FEED_DAYS - 2) :, col] = adj.iloc[-(FROZEN_FEED_DAYS - 1), col]
    assert adj["AAPL"].iloc[-(FROZEN_FEED_DAYS - 1) :].nunique() == 1
    assert frozen_holdings(dataclasses.replace(panel, adj_close=adj)) == []


# --------------------------------------------------------------------------
# anomaly_method_router
# --------------------------------------------------------------------------


def asset(ticker, *, n=504, kurt=1.0):
    return AssetRisk(
        ticker=ticker,
        var_95=0.02,
        var_99=0.03,
        vol_20d=0.2,
        vol_60d=0.2,
        latest_return=0.0,
        n_observations=n,
        excess_kurtosis=kurt,
        change={"vol_20d": 0.0, "vol_60d": 0.0, "var_95": 0.0, "var_99": 0.0},
    )


def bt(ticker, status="calibrated"):
    return BacktestResult(
        ticker=ticker,
        confidence=0.95,
        n_days=504,
        n_breaches=25,
        expected_breaches=25.2,
        breach_rate=25 / 504,
        lr_uc=0.0,
        p_value_uc=1.0,
        lr_ind=0.0,
        p_value_ind=1.0,
        independent=True,
        status=status,
        low_power_warning=False,
        note=None,
        breach_dates=[],
    )


def method_state(assets, statuses=None):
    statuses = statuses or {}
    return {
        # The router reads per_asset only.
        "snapshot": RiskSnapshot(
            as_of=AS_OF, per_asset={a.ticker: a for a in assets}, portfolio=None
        ),
        "backtest": {a.ticker: bt(a.ticker, statuses.get(a.ticker, "calibrated")) for a in assets},
    }


def test_router_low_sample(cfg):
    n = cfg.thresholds.min_observations - 1
    fat = cfg.thresholds.fat_tail_kurtosis + 10
    # Too few rows for a forest, even with fat tails and a failed backtest.
    state = method_state([asset("AAPL", n=n, kurt=fat), asset("MSFT")], {"AAPL": "miscalibrated"})
    assert anomaly_method_router(state, cfg) == "zscore"


def test_router_near_normal_zscore(cfg):
    below = cfg.thresholds.fat_tail_kurtosis - 0.5
    state = method_state([asset("AAPL", kurt=below), asset("MSFT", kurt=0.2)])
    assert anomaly_method_router(state, cfg) == "zscore"


def test_router_miscalibrated(cfg):
    state = method_state([asset("AAPL"), asset("MSFT")], {"MSFT": "miscalibrated"})
    assert anomaly_method_router(state, cfg) == "both"


def test_router_ignores_inconclusive(cfg):
    state = method_state(
        [asset("AAPL"), asset("MSFT")], {"AAPL": "inconclusive", "MSFT": "inconclusive"}
    )
    assert anomaly_method_router(state, cfg) == "zscore"


def test_router_fat_tails_both(cfg):
    fat = cfg.thresholds.fat_tail_kurtosis + 0.5
    # max across holdings: one fat-tailed holding is enough.
    state = method_state([asset("AAPL", kurt=0.5), asset("NVDA", kurt=fat)])
    assert anomaly_method_router(state, cfg) == "both"


def test_router_kurtosis_threshold_is_strict(cfg):
    at = cfg.thresholds.fat_tail_kurtosis
    assert anomaly_method_router(method_state([asset("AAPL", kurt=at)]), cfg) == "zscore"


def test_router_threshold_comes_from_config(cfg):
    state = method_state([asset("AAPL", kurt=4.0)])
    low = dataclasses.replace(
        cfg, thresholds=dataclasses.replace(cfg.thresholds, fat_tail_kurtosis=3.0)
    )
    assert anomaly_method_router(state, cfg) == "zscore"
    assert anomaly_method_router(state, low) == "both"


def test_router_nan_kurtosis_ignored(cfg):
    state = method_state([asset("AAPL", kurt=math.nan), asset("MSFT", kurt=1.0)])
    assert anomaly_method_router(state, cfg) == "zscore"
