"""T3.3: main graph wiring, deterministic stages (Design §4). Offline, no LLM."""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from riskpilot.adapters import market_data as md
from riskpilot.adapters.config_loader import load_config
from riskpilot.graph import build
from riskpilot.graph.build import build_graph, format_result, initial_state, run

AS_OF = dt.date(2026, 11, 27)  # Friday
NOW = dt.datetime(2026, 11, 27, 22, 0, tzinfo=dt.timezone.utc)  # after the close
HOLDINGS = ["AAPL", "MSFT", "NVDA", "JPM", "XOM"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import yfinance

    def boom(*a, **k):
        raise AssertionError("test tried to reach yfinance")

    monkeypatch.setattr(yfinance, "download", boom)
    monkeypatch.setattr(yfinance, "Ticker", boom)


@pytest.fixture(scope="module")
def cfg():
    return load_config(benchmark_probe=lambda t: True)


def with_thresholds(cfg, **kw):
    return dataclasses.replace(cfg, thresholds=dataclasses.replace(cfg.thresholds, **kw))


def with_lookback(cfg, days):
    return dataclasses.replace(cfg, portfolio=dataclasses.replace(cfg.portfolio, lookback_days=days))


class Downloader:
    """Seeded business-day prices. ``crash``: ticker whose last close drops 25%."""

    def __init__(self, *, missing=(), ends=None, crash=None):
        self.missing, self.ends, self.crash = set(missing), ends or {}, crash

    def __call__(self, tickers, start, end):
        out = {}
        for t in tickers:
            if t in self.missing:
                continue
            idx = pd.bdate_range(start, min(end, self.ends.get(t, end)))
            rng = np.random.default_rng(sum(map(ord, t)))
            prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
            if t == self.crash:
                prices[-1] *= 0.75
            volume = 1e6 * np.exp(rng.normal(0, 0.2, len(idx)))
            out[t] = pd.DataFrame({"adj_close": prices, "volume": volume}, index=idx)
        return out


class Fetch:
    """`market_data.fetch_panel` over a fake downloader, recording each call."""

    def __init__(self, tmp_path, downloader=None):
        self.tmp_path, self.downloader = tmp_path, downloader or Downloader()
        self.calls: list[dict] = []

    def __call__(self, cfg, *, as_of, refresh=False):
        self.calls.append({"as_of": as_of, "refresh": refresh})
        return md.fetch_panel(
            cfg,
            as_of=as_of,
            refresh=refresh,
            cache_dir=self.tmp_path,
            downloader=self.downloader,
            clock=lambda: NOW,
        )


def visited(cfg, fetch, as_of=AS_OF):
    """Node names in execution order, plus the final state."""
    graph = build_graph(cfg, fetch=fetch)
    names = []
    for update in graph.stream(initial_state(cfg, as_of), stream_mode="updates"):
        names += list(update)
    return names, graph.invoke(initial_state(cfg, as_of))


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------


def test_graph_runs_end_to_end(cfg, tmp_path):
    state = run(cfg, as_of=AS_OF, fetch=Fetch(tmp_path, Downloader(crash="NVDA")))

    assert state["errors"] == []
    assert state["as_of"] == AS_OF and state["refetch_count"] == 0
    assert state["data_quality"] == {"stale": False, "missing": [], "frozen": [], "n_rows": 755}
    assert list(state["returns"].columns) == list(cfg.universe)  # full universe
    assert list(state["snapshot"].per_asset) == HOLDINGS  # holdings only
    assert list(state["backtest"]) == HOLDINGS
    assert state["anomaly_method"] in ("zscore", "both")

    # The crash is detected, merged, and escalated.
    crash = [r for r in state["merged_anomalies"] if r.ticker == "NVDA" and r.observed_on == AS_OF]
    assert any(r.metric == "return" and r.severity == "high" for r in crash)
    assert "NVDA" in state["escalated_tickers"]
    assert state["escalated_tickers"] == [e.ticker for e in state["escalations"]]
    assert len(state["escalations"]) <= cfg.thresholds.escalation.max_investigations


def test_graph_ends_after_select_escalations(cfg, tmp_path):
    names, state = visited(cfg, Fetch(tmp_path, Downloader(crash="NVDA")))
    detectors = ["iforest", "zscore"] if state["anomaly_method"] == "both" else ["zscore"]
    assert names[:3] == ["fetch_data", "compute_risk", "backtest_var"]
    assert sorted(names[3:-2]) == detectors
    assert names[-2:] == ["merge_anomalies", "select_escalations"]  # then END
    assert state["escalations"]  # it ends even with escalations pending


def test_missing_holding_aborts_before_compute_risk(cfg, tmp_path):
    fetch = Fetch(tmp_path, Downloader(missing=["XOM"]))
    names, state = visited(cfg, fetch)

    assert names == ["fetch_data", "refetch", "abort_run"]
    assert [c["refresh"] for c in fetch.calls[:2]] == [False, True]  # one cache-bypassing refetch
    assert len(state["errors"]) == 1 and "XOM" in state["errors"][0]
    assert "XOM" in state["data_quality"]["missing"]
    assert "snapshot" not in state and "backtest" not in state and "returns" not in state
    assert state["weights"] == cfg.portfolio.weights  # never renormalized


def test_stale_holding_refetches_once_then_runs(cfg, tmp_path):
    stale = (pd.Timestamp(AS_OF) - pd.offsets.BDay(10)).date()
    fetch = Fetch(tmp_path, Downloader(ends={"JPM": stale}))
    names, state = visited(cfg, fetch)

    assert names[:3] == ["fetch_data", "refetch", "compute_risk"]
    assert state["refetch_count"] == 1
    assert state["data_quality"]["stale"] is True  # proceeds on the best data available
    assert state["errors"] == [] and state["escalated_tickers"] is not None


def test_missing_context_ticker_does_not_stop_run(cfg, tmp_path):
    names, state = visited(cfg, Fetch(tmp_path, Downloader(missing=["GOOGL"])))
    assert "refetch" not in names and "abort_run" not in names
    assert "GOOGL" in state["data_quality"]["missing"]
    assert "GOOGL" in state["panel"].unavailable and state["errors"] == []


def test_both_branch_runs_forest_alongside_zscore(cfg, tmp_path):
    fat = with_thresholds(cfg, fat_tail_kurtosis=-10.0)  # every holding "fat-tailed"
    names, state = visited(fat, Fetch(tmp_path))

    assert state["anomaly_method"] == "both"
    assert {"zscore", "iforest"} <= set(names)
    assert names.count("merge_anomalies") == 1  # the join runs once, after both
    assert set(state["iforest_scores"]) == set(HOLDINGS)
    methods = {r.method for r in state["anomalies"]}  # raw reducer: both detectors appended
    assert methods == {"zscore", "iforest"}


def test_low_sample_runs_zscore_only(cfg, tmp_path):
    short = with_lookback(cfg, cfg.thresholds.min_observations - 50)  # n < min_observations
    names, state = visited(short, Fetch(tmp_path))

    assert state["anomaly_method"] == "zscore"
    assert "iforest" not in names
    assert state.get("iforest_scores") is None
    assert all(r.method == "zscore" for r in state["anomalies"])


# --------------------------------------------------------------------------
# Headless printout
# --------------------------------------------------------------------------


def test_format_result_reports_every_stage(cfg, tmp_path):
    text = format_result(run(cfg, as_of=AS_OF, fetch=Fetch(tmp_path, Downloader(crash="NVDA"))))
    for heading in ("Portfolio", "Per asset", "Backtest", "Anomalies: method", "Escalations: "):
        assert heading in text
    assert all(t in text for t in HOLDINGS)


def test_format_result_on_abort(cfg, tmp_path):
    text = format_result(run(cfg, as_of=AS_OF, fetch=Fetch(tmp_path, Downloader(missing=["XOM"]))))
    assert "ERROR" in text and "XOM" in text
    assert "no snapshot" in text


def test_main_prints_result(cfg, tmp_path, monkeypatch, capsys):
    # main() uses the default fetch, which calls market_data.fetch_panel at run
    # time: point that at the fake downloader and a temporary cache.
    real = md.fetch_panel
    fake = Downloader(crash="NVDA")
    monkeypatch.setattr(
        md,
        "fetch_panel",
        lambda c, **kw: real(c, **kw, cache_dir=tmp_path, downloader=fake, clock=lambda: NOW),
    )
    monkeypatch.setattr(build, "load_config", lambda: cfg)

    build.main(["--as-of", AS_OF.isoformat()])
    out = capsys.readouterr().out
    assert f"as_of {AS_OF}" in out and "Escalations:" in out and "NVDA" in out
