"""T2.2: minimal dashboard. Offline: prices come from a fake downloader."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from riskpilot.adapters import config_loader, market_data
from riskpilot.core.returns import compute_returns
from riskpilot.core.risk import compute_asset_risks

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
    expected = compute_asset_risks(
        compute_returns(panel, cfg.thresholds.min_observations).returns,
        cfg.portfolio_tickers,
        lookback_days=cfg.portfolio.lookback_days,
        direction_lag_days=cfg.thresholds.direction_lag_days,
    )
    for t in HOLDINGS:
        assert table.loc[t, "VaR 95%"] == pytest.approx(expected[t].var_95)
        assert table.loc[t, "Vol 20d"] == pytest.approx(expected[t].vol_20d)
        assert table.loc[t, "Obs"] == cfg.portfolio.lookback_days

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
