"""T2.2/T3.3: dashboard, with Run invoking the graph. Offline: fake downloader."""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from riskpilot.adapters import config_loader, market_data
from riskpilot.core.returns import compute_returns
from riskpilot.core import risk
from riskpilot.core.risk import compute_snapshot

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")
HOLDINGS = ["AAPL", "MSFT", "NVDA", "JPM", "XOM"]


def fake_downloader(tickers, start, end):
    idx = pd.bdate_range(start, end)
    out = {}
    for t in tickers:
        rng = np.random.default_rng(sum(map(ord, t)))
        prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
        out[t] = pd.DataFrame({"adj_close": prices, "volume": np.full(len(idx), 1e6)}, index=idx)
    return out


class Offline:
    """Records the dashboard's fetches; ``downloader`` can be swapped per test."""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.downloader = fake_downloader
        self.calls: list[dict] = []


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Route the dashboard's fetch and config load away from the network."""
    state = Offline(tmp_path)
    real_fetch = market_data.fetch_panel
    real_load = config_loader.load_config

    def fetch(cfg, **kw):
        state.calls.append(kw)
        return real_fetch(cfg, cache_dir=state.cache_dir, downloader=state.downloader, **kw)

    monkeypatch.setattr(market_data, "fetch_panel", fetch)
    monkeypatch.setattr(
        config_loader,
        "load_config",
        lambda *a, **kw: real_load(*a, **{**kw, "benchmark_probe": lambda t: True}),
    )
    st.cache_data.clear()
    yield state
    st.cache_data.clear()


def test_dashboard_does_not_run_pipeline_on_load(offline):
    at = AppTest.from_file(APP, default_timeout=30).run()

    assert not at.exception
    assert offline.calls == []  # no fetch without Run
    assert len(at.main.dataframe) == 0  # only the sidebar's weights table exists
    assert len(at.sidebar.dataframe) == 1
    assert "Run" in at.info[0].value

    # Changing a widget reruns the script; it still must not fetch.
    at.sidebar.number_input[0].set_value(400).run()
    assert offline.calls == []


def test_run_button_renders_per_asset_table(offline):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.checkbox[0].check().run()
    at.sidebar.date_input[0].set_value(dt.date(2024, 6, 28)).run()
    at.sidebar.button(key="run").click().run()

    assert not at.exception
    assert len(offline.calls) == 1
    assert not at.error

    table = at.main.dataframe[0].value
    assert list(table.index) == HOLDINGS  # holdings only, no context tickers
    assert {"VaR 95%", "VaR 99%", "Vol 20d", "Vol 60d", "Δ Vol 20d"} <= set(table.columns)

    # The figures are exactly the core functions' output: nothing recomputed.
    cfg = config_loader.load_config()
    panel = market_data.fetch_panel(cfg, as_of=dt.date(2024, 6, 28))  # test's own fetch
    snap = compute_snapshot(
        compute_returns(panel, cfg.thresholds.min_observations).returns,
        cfg.portfolio.weights,
        as_of=panel.as_of,
        lookback_days=cfg.portfolio.lookback_days,
        direction_lag_days=cfg.thresholds.direction_lag_days,
    )
    for t in HOLDINGS:
        assert table.loc[t, "VaR 95%"] == pytest.approx(snap.per_asset[t].var_95)
        assert table.loc[t, "Vol 20d"] == pytest.approx(snap.per_asset[t].vol_20d)
        assert table.loc[t, "Obs"] == cfg.portfolio.lookback_days

    # Row 1 portfolio cards and the correlation matrix, from the same snapshot.
    cards = {m.label: m.value for m in at.main.metric}
    assert cards["Portfolio VaR 95% (historical)"] == f"{snap.portfolio.portfolio_var_95:.2%}"
    assert cards["VaR 95% (var-cov)"] == f"{snap.portfolio.portfolio_var_95_vcv:.2%}"
    assert cards["Diversification benefit"] == f"{snap.portfolio.diversification_benefit:.2%}"
    # Annotation deltas carry no arrow: Streamlit would infer one from the
    # text, e.g. an up arrow on "divergence -0.20%".
    no_arrow = 2  # MetricDirection.NONE; Streamlit would otherwise show UP here
    arrows = {m.label: m.proto.direction for m in at.main.metric}
    assert arrows["Last data"] == arrows["VaR 95% (var-cov)"] == no_arrow
    corr = at.main.dataframe[1].value
    assert list(corr.index) == HOLDINGS == list(corr.columns)  # no context tickers
    pd.testing.assert_frame_equal(corr, snap.portfolio.correlation_matrix, check_names=False)

    # A later widget change redraws the stored result without fetching again.
    at.sidebar.multiselect[0].unselect("VaR 99%").run()
    assert len(offline.calls) == 2  # the app's one fetch plus the test's own
    assert "VaR 99%" not in at.main.dataframe[0].value.columns


def test_short_holding_shows_error_not_crash(offline):
    def missing_nvda(tickers, start, end):
        return {t: f for t, f in fake_downloader(tickers, start, end).items() if t != "NVDA"}

    offline.downloader = missing_nvda
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.button(key="run").click().run()

    assert not at.exception
    assert any("NVDA" in e.value for e in at.error)  # InsufficientHistoryError
    assert any("NVDA" in w.value for w in at.warning)  # listed as unavailable
    assert len(at.main.dataframe) == 0  # no per-asset table on a failed run


def test_negative_diversification_benefit_is_displayed_not_raised(offline, monkeypatch):
    real = risk.compute_snapshot

    def negative_benefit(*a, **kw):
        snap = real(*a, **kw)
        p = dataclasses.replace(snap.portfolio, diversification_benefit=-0.0012)
        return dataclasses.replace(snap, portfolio=p)

    monkeypatch.setattr(risk, "compute_snapshot", negative_benefit)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.button(key="run").click().run()

    assert not at.exception and not at.error
    assert any("isn't subadditive" in w.value for w in at.warning)
    assert {m.label: m.value for m in at.main.metric}["Diversification benefit"] == "-0.12%"
    assert len(at.main.dataframe) == 2  # the rest of the page still renders


def test_run_invokes_the_graph(offline):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.button(key="run").click().run()

    assert not at.exception and not at.error
    state, cfg = at.session_state["riskpilot_result"]
    # Every deterministic stage's output is in the stored state, not just the snapshot.
    assert list(state["snapshot"].per_asset) == HOLDINGS
    assert list(state["backtest"]) == HOLDINGS
    assert state["anomaly_method"] in ("zscore", "both")
    assert state["merged_anomalies"] is not None
    assert state["escalated_tickers"] == [e.ticker for e in state["escalations"]]
    assert state["refetch_count"] == 0 and state["errors"] == []


def test_missing_holding_refetches_once_bypassing_cache(offline):
    def missing_nvda(tickers, start, end):
        return {t: f for t, f in fake_downloader(tickers, start, end).items() if t != "NVDA"}

    offline.downloader = missing_nvda
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.button(key="run").click().run()

    assert not at.exception
    assert [c.get("refresh", False) for c in offline.calls] == [False, True]
    state, _ = at.session_state["riskpilot_result"]
    assert state["refetch_count"] == 1 and "snapshot" not in state
    assert "NVDA" in state["errors"][0]
