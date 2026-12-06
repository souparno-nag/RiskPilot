"""T2.2/T3.3/T7.1: the dashboard, with Run invoking the graph.

Offline: fake prices, and the LLM client factory replaced in every test, so
no test can reach a provider (claude-cli included). Logs and stored runs go
to tmp_path.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import re

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from test_fanout import Downloader, commentary_reply, reply

from riskpilot.adapters import config_loader, investigation_log, llm, market_data, review_log, run_store
from riskpilot.graph import build
from riskpilot.models import Claim, CommentaryDraft, GuardrailReport, InvestigationResult, ReviewVerdict, ToolCall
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


class NoLLM:
    """What `LLMClient.from_config` returns by default here: a client with a
    configuration problem, so runs are metrics-only and nothing is called."""

    problem = "test: no LLM configured"
    provider, model, records = "none", None, []

    def describe(self):
        return "none"

    def call(self, *a, **k):
        raise AssertionError("NoLLM was called")


class DashLLM:
    """A scripted pipeline LLM: each investigation calls recompute_vol on the
    run date, then concludes market-wide; the writer's reply passes the
    guardrail; the reviewer affirms. Thread-safe: replies depend on the prompt."""

    problem = None
    provider, model = "fake", "test/dash-model"

    def __init__(self, as_of: dt.date):
        self.as_of = as_of
        self.records: list = []
        self.stages: list[str] = []

    def describe(self):
        return "fake (test/dash-model)"

    def call(self, prompt, *, stage, errors=None):
        self.stages.append(stage)
        if stage == "commentary":
            return reply(commentary_reply(prompt))
        if stage == "reviewer":
            return reply({"verdict": "affirm", "reasoning": "The draft matches DATA."})
        ticker = re.search(r"investigating why (\S+) was flagged", prompt).group(1)
        common = {"working_hypothesis": "market_wide", "working_confidence": "high", "reasoning": f"{ticker} moved."}
        if "(none yet)" in prompt:
            args = {"ticker": ticker, "date": self.as_of.isoformat()}
            return reply({"action": "call_tool", "tool": "recompute_vol", "args": args, **common})
        return reply({"action": "conclude", **common})


class Offline:
    """Records the dashboard's fetches; ``downloader`` and ``llm`` can be swapped per test."""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.downloader = fake_downloader
        self.calls: list[dict] = []
        self.llm = NoLLM()
        self.hosted = False
        self.runs_dir = cache_dir / "runs"


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Route the dashboard's fetch, config load, LLM client and logs away from
    the network and the repo."""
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
    monkeypatch.setattr(llm.LLMClient, "from_config", classmethod(lambda cls, cfg, **kw: state.llm))
    monkeypatch.setattr(llm, "is_hosted", lambda *a, **k: state.hosted)
    real_inv, real_rev = investigation_log.InvestigationLog, review_log.ReviewLog
    monkeypatch.setattr(investigation_log, "InvestigationLog", lambda: real_inv(tmp_path / "inv.jsonl"))
    monkeypatch.setattr(review_log, "ReviewLog", lambda: real_rev(tmp_path / "rev.jsonl"))
    monkeypatch.setattr(run_store, "DEFAULT_RUNS_DIR", state.runs_dir)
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
    assert len(at.main.dataframe) == 4  # the rest of the page still renders: table, corr, backtest, run details


def test_run_invokes_the_graph(offline):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.button(key="run").click().run()

    assert not at.exception and not at.error
    state = at.session_state["riskpilot_result"]["state"]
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
    state = at.session_state["riskpilot_result"]["state"]
    assert state["refetch_count"] == 1 and "snapshot" not in state
    assert "NVDA" in state["errors"][0]


# --------------------------------------------------------------------------
# T7.1: panels, the LLM half, hosted mode, the budget
# --------------------------------------------------------------------------

AS_OF = dt.date(2024, 6, 28)  # a Friday; the crash is that day's close


def run_point_in_time(at, as_of=AS_OF):
    at.sidebar.checkbox[0].check().run()
    at.sidebar.date_input[0].set_value(as_of).run()
    at.sidebar.button(key="run").click().run(timeout=60)
    return at


def texts(at) -> str:
    """Every markdown, caption, info, warning and expander label on the page."""
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [i.value for i in at.info] + [w.value for w in at.warning] + [e.label for e in at.expander]
    return "\n".join(parts)


def test_metrics_only_run_has_every_deterministic_panel(offline):
    offline.downloader = Downloader(crash={"NVDA"})
    at = run_point_in_time(AppTest.from_file(APP, default_timeout=30).run())
    assert not at.exception and not at.error
    result = at.session_state["riskpilot_result"]
    state = result["state"]

    # Row 1: the anomaly card counts the merged anomalies; escalated rows are flagged.
    cards = {m.label: m.value for m in at.main.metric}
    assert cards["Anomalies"] == str(len(state["merged_anomalies"]))
    table = at.main.dataframe[0].value
    assert "NVDA" in state["escalated_tickers"] and table.loc["NVDA", "Flag"] == "⚠ escalated"
    assert all(table.loc[t, "Flag"] == "" for t in HOLDINGS if t not in state["escalated_tickers"])

    # Row 3: breaches and expected first, then the p-value, then the three-state badge.
    bt = at.main.dataframe[2].value
    assert list(bt.columns[:2]) == ["Breaches", "Expected"]
    assert list(bt.columns).index("Kupiec p-value") < list(bt.columns).index("Status")
    for t in HOLDINGS:
        b = state["backtest"][t]
        assert bt.loc[t, "Breaches"] == b.n_breaches
        assert bt.loc[t, "Status"].endswith(b.status)
        assert ("(low power)" in bt.loc[t, "Kupiec p-value"]) == b.low_power_warning
    assert at.selectbox(key="breach_ticker").options == HOLDINGS

    # No LLM configured: escalations listed, not investigated; the notice says why.
    page = texts(at)
    assert "Escalated, not investigated in this run" in page and "**NVDA**" in page
    assert "LLM not configured: test: no LLM configured" in page
    assert result["llm"] is None and result["timeline"][-1][1] == "select_escalations"
    assert not offline.runs_dir.exists()  # nothing stored without commentary


def test_local_run_investigates_writes_and_stores(offline):
    offline.downloader = Downloader(crash={"NVDA"})
    offline.llm = DashLLM(AS_OF)
    at = run_point_in_time(AppTest.from_file(APP, default_timeout=30).run())
    assert not at.exception and not at.error
    result = at.session_state["riskpilot_result"]
    state = result["state"]
    assert not result["timed_out"] and result["budget_s"] == 180

    # Row 4: the investigation card with its badge, counts and evidence chain.
    page = texts(at)
    assert {"investigator", "commentary", "reviewer"} <= set(offline.llm.stages)
    nvda = next(r for r in state["investigations"] if r.ticker == "NVDA")
    assert nvda.hypothesis == "market_wide" and nvda.terminated_by == "concluded"
    assert "Evidence chain (1 tool calls)" in page and "1 tools · concluded" in page
    assert "`recompute_vol(ticker=NVDA, date=2024-06-28)`" in page
    assert "Market-wide" in page and "Investigator reasoning" in page

    # Row 5: the badges, the final text, reviewer notes and guardrail detail.
    assert state["guardrail"].passed
    assert re.search(r"✓ verified \(\d+ claims\)", page) and "✓ affirmed" in page
    assert "corrected after" not in page
    assert state["final_commentary"]["NVDA"] in page
    assert "Reviewer notes" in page and "Guardrail detail" in page

    # Per-stage timings, and the run saved for the hosted demo.
    stages = [n for _, n in result["timeline"]]
    assert stages.index("compute_risk") < stages.index("investigate") < stages.index("guardrail_check")
    saved = run_store.latest(runs_dir=offline.runs_dir)
    assert saved is not None and saved.as_of == AS_OF and saved.provider == "fake"
    assert saved.final_commentary == state["final_commentary"] and saved.timeline
    assert [r.ticker for r in saved.investigations] == [r.ticker for r in state["investigations"]]
    assert saved.investigations[0].evidence_chain[0].tool == "recompute_vol"
    assert "Saved for the hosted demo" in page


def stored_run(as_of: dt.date) -> run_store.StoredRun:
    claim = Claim("Portfolio VaR is 3.28%.", None, "portfolio_var_95", 0.0328, None, "portfolio_var_95", "verified")
    return run_store.StoredRun(
        as_of=as_of,
        run_at=dt.datetime(2026, 12, 1, 9, 30, tzinfo=dt.timezone.utc),
        provider="claude-cli",
        model="stored-model",
        escalated_tickers=["NVDA"],
        investigations=[InvestigationResult(
            "NVDA", "market_wide", "high",
            [ToolCall("compare_to_benchmark", {"ticker": "NVDA"}, "SPY vol 78%", {"benchmark_vol": 0.78}, True, None)],
            "stored reasoning", 1, "concluded", "stored-model",
        )],  # fmt: skip
        draft=CommentaryDraft("Stored summary.", {"NVDA": "Stored NVDA text."}, "stored-model", 10, 5),
        review=ReviewVerdict("commit", "adds a point", None, "Stored observation.", False, "stored-model"),
        final_commentary={"portfolio_summary": "Stored summary.", "NVDA": "Stored NVDA text.",
                          "added_observation": "Stored observation."},  # fmt: skip
        guardrail=GuardrailReport([claim], 1, 0, 0, 0, 0, 0, True),
        correction_attempts=1,
    )


def test_hosted_mode_shows_the_stored_run_and_calls_no_llm(offline, monkeypatch):
    offline.hosted = True

    def no_client(cls, cfg, **kw):
        raise AssertionError("hosted mode built an LLM client")

    monkeypatch.setattr(llm.LLMClient, "from_config", classmethod(no_client))
    run_store.save(stored_run(dt.date(2020, 3, 20)), offline.runs_dir)
    run_store.save(dataclasses.replace(stored_run(AS_OF), run_at=dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)),
                   offline.runs_dir)  # fmt: skip
    offline.downloader = Downloader(crash={"NVDA"})
    at = run_point_in_time(AppTest.from_file(APP, default_timeout=30).run())
    assert not at.exception and not at.error
    result = at.session_state["riskpilot_result"]

    # Metrics are live; the LLM half is the stored run for the same date (older,
    # but preferred over the newer 2020 run), named with its provider and model.
    assert result["hosted"] and result["llm"] is None
    assert result["state"]["snapshot"] is not None and not result["state"]["investigations"]
    assert result["stored"].as_of == AS_OF
    page = texts(at)
    assert "stored run for **2024-06-28**" in page and "**claude-cli** (stored-model)" in page
    assert "This demo makes no LLM calls" in page
    assert "Stored summary." in page and "Stored NVDA text." in page and "Stored observation." in page
    assert "↻ corrected after 1 retry" in page and "✓ committed" in page
    assert "`compare_to_benchmark(ticker=NVDA)`" in page
    assert "is for" not in page  # same date: no mismatch warning
    assert "Hosted demo" in "\n".join(c.value for c in at.sidebar.caption)


def test_hosted_mode_warns_when_the_stored_run_is_another_date(offline):
    offline.hosted = True
    run_store.save(stored_run(dt.date(2020, 3, 20)), offline.runs_dir)
    at = run_point_in_time(AppTest.from_file(APP, default_timeout=30).run())
    assert not at.exception
    assert "The stored run is for 2020-03-20, not 2024-06-28" in texts(at)


def test_hosted_mode_without_a_stored_run(offline):
    offline.hosted = True
    at = run_point_in_time(AppTest.from_file(APP, default_timeout=30).run())
    assert not at.exception and not at.error
    assert "no stored run is available yet" in texts(at)


def test_spent_budget_renders_metrics_only(offline, monkeypatch):
    """A budget already spent: no writer call, no commentary, a timeout notice;
    the metrics still render and nothing is stored."""
    monkeypatch.setattr(build, "budget_seconds", lambda cfg: 0.0)
    offline.downloader = Downloader(crash={"NVDA"})
    offline.llm = DashLLM(AS_OF)
    at = run_point_in_time(AppTest.from_file(APP, default_timeout=30).run())
    assert not at.exception
    result = at.session_state["riskpilot_result"]
    assert "commentary" not in offline.llm.stages and "reviewer" not in offline.llm.stages
    assert result["state"]["snapshot"] is not None and len(at.main.dataframe) >= 3
    assert result["state"].get("final_commentary") is None
    notice = [w for w in at.warning if "whole-run budget ran out at the commentary writer" in w.value]
    assert len(notice) == 1 and notice[0].icon == "⏱️"
    assert not offline.runs_dir.exists()


def test_writer_notes_go_to_run_details_not_red(offline, monkeypatch):
    """A draft kept over the length limits is a note, not a failure: it still
    passed the reviewer and the guardrail."""
    from riskpilot.agents import commentary as commentary_mod

    real = commentary_mod.write_commentary

    def noisy(*args, errors=None, **kwargs):
        draft = real(*args, errors=errors, **kwargs)
        errors.append("commentary: kept a draft with problems: the JPM section has 5 sentences: write 2–4")
        return draft

    monkeypatch.setattr(commentary_mod, "write_commentary", noisy)
    offline.downloader = Downloader(crash={"NVDA"})
    offline.llm = DashLLM(AS_OF)
    at = run_point_in_time(AppTest.from_file(APP, default_timeout=30).run())
    assert not at.exception and not at.error
    assert "Writer note: kept a draft with problems: the JPM section has 5 sentences" in texts(at)
