"""T4.1: diagnostic tools (Design §12.0). Synthetic data only, no network."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math

import numpy as np
import pandas as pd
import pytest

from riskpilot.core import diagnostics as dg
from riskpilot.core.backtest import run_backtests
from riskpilot.core.returns import log_returns
from riskpilot.core.risk import annualized_vol
from riskpilot.models import BacktestResult, MarketPanel, ToolCall

AS_OF = dt.date(2020, 3, 20)
N_ROWS = 760  # ~ backtest_window + lookback_days + slack
HOLDINGS = ["AAPL", "MSFT", "XOM"]
CONTEXT = ["SPY", "GOOGL"]  # XOM's peers CVX/COP are never fetched
DATE = "2020-03-18"

# The LLM-facing arguments for a valid call of each tool.
VALID_ARGS = {
    "compare_to_benchmark": {"ticker": "AAPL", "date": DATE},
    "check_peer_correlation": {"ticker": "AAPL", "window": 20},
    "recompute_vol": {"ticker": "AAPL", "date": DATE},
    "check_volume_profile": {"ticker": "AAPL", "date": DATE},
    "find_historical_analogs": {"ticker": "AAPL", "date": DATE, "window": 20},
    "decompose_drawdown": {"ticker": "AAPL", "window": 60},
    "check_breach_clustering": {"ticker": "AAPL"},
    "check_data_integrity": {"ticker": "AAPL", "date": DATE},
}

# The result_values keys design §12.0 promises for each tool.
SPEC_KEYS = {
    "compare_to_benchmark": {"ticker_vol", "benchmark_vol", "ratio", "benchmark_elevated"},
    "check_peer_correlation": {"corr_current", "corr_baseline", "delta", "breakdown", "peers_used"},
    "recompute_vol": {"vol_10d", "vol_20d", "vol_60d", "survives_all"},
    "check_volume_profile": {"volume", "avg_20d", "ratio", "confirmed"},
    "find_historical_analogs": {"analog_dates", "subsequent_20d_vol", "mean_outcome"},
    "decompose_drawdown": {"max_dd", "worst_single_day", "shape"},
    "check_breach_clustering": {"breach_dates", "max_consecutive", "clustered"},
    "check_data_integrity": {"gaps", "zero_volume_days", "repeated_prices", "suspect"},
}


def make_panel(px: pd.DataFrame | None = None, vol: pd.DataFrame | None = None, seed: int = 0):
    idx = pd.bdate_range(end=AS_OF, periods=N_ROWS)
    rng = np.random.default_rng(seed)
    tickers = HOLDINGS + CONTEXT
    if px is None:
        market = rng.normal(0, 0.01, len(idx))
        px = pd.DataFrame(
            {t: 100 * np.exp(np.cumsum(0.7 * market + rng.normal(0, 0.008, len(idx)))) for t in tickers},
            index=idx,
        )
    if vol is None:
        vol = pd.DataFrame(
            {t: 1e6 * np.exp(rng.normal(0, 0.2, len(idx))) for t in px.columns}, index=px.index
        )
    return MarketPanel(
        adj_close=px,
        volume=vol,
        portfolio_tickers=HOLDINGS,
        context_tickers=CONTEXT,
        as_of=AS_OF,
        fetched_at=dt.datetime(2020, 3, 21, 12),
        last_data_date=AS_OF,
        unavailable={"CVX": "no data returned", "COP": "no data returned"},
    )


def make_state(panel: MarketPanel, ticker: str = "AAPL", peers=("MSFT", "GOOGL")) -> dict:
    """What the T5.2 Send payload carries for one escalated ticker."""
    returns = log_returns(panel.adj_close)
    backtest = run_backtests(
        returns,
        panel.portfolio_tickers,
        window=250,
        lookback_days=504,
        confidence=0.95,
        kupiec_alpha=0.05,
        christoffersen_alpha=0.05,
        min_breaches_for_conclusive=5,
        low_power_breach_threshold=25,
    )
    return {
        "ticker": ticker,
        "panel": panel,
        "returns": returns,
        "backtest": backtest,
        "peers": list(peers),
        "benchmark": "SPY",
    }


@pytest.fixture(scope="module")
def state():
    return make_state(make_panel())


def assert_well_formed(call: ToolCall, name: str, args: dict):
    assert isinstance(call, ToolCall)
    assert call.tool == name
    assert call.args == args  # the LLM's arguments only, never the data
    assert isinstance(call.result_summary, str) and call.result_summary
    assert isinstance(call.result_values, dict)
    assert call.changed_hypothesis is None  # labelled later, at conclusion
    json.dumps(call.result_values)  # loggable to investigator_log.jsonl as-is
    for v in call.result_values.values():
        for x in v if isinstance(v, list) else [v]:
            assert not (isinstance(x, float) and not math.isfinite(x))


# --------------------------------------------------------------------------
# Named tests (tasks.md T4.1, design §15)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(VALID_ARGS))
def test_each_tool_returns_toolcall(state, name):
    args = VALID_ARGS[name]
    spec = dg.TOOLS[name]

    # Called directly, with context passed by keyword...
    direct = spec.fn(**args, **{k: state[k] for k in spec.context})
    # ...and through the dispatcher's entry point, from the state dict.
    via_dispatch = dg.call_tool(name, args, state)

    for call in (direct, via_dispatch):
        assert call.error is None, call.result_summary
        assert_well_formed(call, name, args)
        assert SPEC_KEYS[name] <= set(call.result_values)
    assert direct.result_values == via_dispatch.result_values


BAD_CALLS = [
    # (tool, LLM args, state overrides, expected error code)
    ("compare_to_benchmark", {"ticker": "ZZZZ", "date": DATE}, {}, "data_unavailable"),
    ("compare_to_benchmark", {"ticker": "AAPL", "date": "not a date"}, {}, "bad_args"),
    ("compare_to_benchmark", {"ticker": "AAPL", "date": 20200318}, {}, "bad_args"),
    ("compare_to_benchmark", {"ticker": "AAPL", "date": "1990-01-02"}, {}, "bad_args"),
    ("compare_to_benchmark", {"ticker": "AAPL", "date": "2021-01-04"}, {}, "bad_args"),
    ("compare_to_benchmark", {"ticker": "SPY", "date": DATE}, {}, "bad_args"),
    ("compare_to_benchmark", {"ticker": "AAPL", "date": DATE}, {"benchmark": "QQQ"}, "data_unavailable"),
    ("compare_to_benchmark", {"ticker": "", "date": DATE}, {}, "bad_args"),
    ("check_peer_correlation", {"ticker": "AAPL", "window": 0}, {}, "bad_args"),
    ("check_peer_correlation", {"ticker": "AAPL", "window": "twenty"}, {}, "bad_args"),
    ("check_peer_correlation", {"ticker": "AAPL", "window": True}, {}, "bad_args"),
    ("check_peer_correlation", {"ticker": "AAPL", "window": 9999}, {}, "bad_args"),
    ("check_peer_correlation", {"ticker": "XOM", "window": 20}, {"peers": ["CVX", "COP"]}, "peer_data_unavailable"),
    ("check_peer_correlation", {"ticker": "AAPL", "window": 20}, {"peers": []}, "no_peer_group"),
    ("recompute_vol", {"ticker": "AAPL", "date": "2017-06-01"}, {}, "insufficient_data"),
    ("check_volume_profile", {"ticker": "CVX", "date": DATE}, {}, "data_unavailable"),
    ("find_historical_analogs", {"ticker": "AAPL", "date": "2017-06-01", "window": 20}, {}, "insufficient_data"),
    ("decompose_drawdown", {"ticker": "AAPL", "window": -3}, {}, "bad_args"),
    ("check_breach_clustering", {"ticker": "SPY"}, {}, "data_unavailable"),
    ("check_data_integrity", {"ticker": "COP", "date": DATE}, {}, "data_unavailable"),
    # Dispatcher-level failures: never reach the tool body.
    ("no_such_tool", {"ticker": "AAPL"}, {}, "unknown_tool"),
    ("recompute_vol", {"ticker": "AAPL"}, {}, "bad_args"),  # missing date
    ("recompute_vol", {"ticker": "AAPL", "date": DATE, "window": 20}, {}, "bad_args"),
    ("recompute_vol", ["AAPL", DATE], {}, "bad_args"),  # not an object
    ("check_volume_profile", {"ticker": "AAPL", "date": DATE}, {"panel": None}, "context_unavailable"),
    ("check_breach_clustering", {"ticker": "AAPL"}, {"backtest": None}, "context_unavailable"),
]


@pytest.mark.parametrize("name, args, override, code", BAD_CALLS)
def test_tool_error_does_not_raise(state, name, args, override, code):
    call = dg.call_tool(name, args, {**state, **override})

    assert isinstance(call, ToolCall)
    assert call.error == code, call.result_summary
    assert call.result_values["error"] == code
    assert call.result_values["message"]
    assert call.result_summary.startswith(f"{name} could not run")
    json.dumps(call.result_values)


def test_tool_error_does_not_raise_on_bad_context(state):
    """Called directly with context of the wrong type, or data that breaks
    the maths, every tool still returns an error `ToolCall`."""
    junk = {"panel": "panel", "returns": [1, 2, 3], "backtest": 7, "peers": 5, "benchmark": None}
    for name, args in VALID_ARGS.items():
        spec = dg.TOOLS[name]
        call = spec.fn(**args, **{k: junk[k] for k in spec.context})
        assert call.error is not None, name
        assert call.result_values["error"] == call.error

    # Data with an unusable index: unexpected failures become internal_error, not raises.
    weird = state["returns"].reset_index(drop=True)
    call = dg.recompute_vol("AAPL", DATE, returns=weird)
    assert call.error in {"internal_error", "bad_args"}
    # Missing context arguments entirely.
    assert dg.recompute_vol("AAPL", DATE).error == "bad_args"


def test_empty_peer_list_is_explicit(state):
    call = dg.call_tool("check_peer_correlation", {"ticker": "AAPL", "window": 20}, {**state, "peers": []})
    assert call.error == "no_peer_group"
    assert call.result_values["message"] == "no peer group configured for AAPL"


# --------------------------------------------------------------------------
# The argument split
# --------------------------------------------------------------------------


def test_llm_args_and_context_are_split():
    expected = {
        "compare_to_benchmark": (("ticker", "date"), ("returns", "benchmark")),
        "check_peer_correlation": (("ticker", "window"), ("returns", "peers")),
        "recompute_vol": (("ticker", "date"), ("returns",)),
        "check_volume_profile": (("ticker", "date"), ("panel",)),
        "find_historical_analogs": (("ticker", "date", "window"), ("returns",)),
        "decompose_drawdown": (("ticker", "window"), ("panel",)),
        "check_breach_clustering": (("ticker",), ("backtest", "returns")),
        "check_data_integrity": (("ticker", "date"), ("panel",)),
    }
    assert {n: (s.llm_args, s.context) for n, s in dg.TOOLS.items()} == expected
    assert all(s.description for s in dg.TOOLS.values())


def test_llm_cannot_supply_context(state):
    """An LLM that tries to pass data in its arguments is refused, so it can
    never substitute its own numbers for the state's."""
    args = {"ticker": "AAPL", "date": DATE, "returns": {"AAPL": [0.5, -0.5]}}
    call = dg.call_tool("recompute_vol", args, state)
    assert call.error == "bad_args"
    assert "unexpected returns" in call.result_values["message"]
    assert call.args == args  # recorded as sent, never used


def test_args_are_recorded_as_given(state):
    call = dg.call_tool("check_peer_correlation", {"ticker": "aapl", "window": "20"}, state)
    assert call.error is None
    assert call.args == {"ticker": "aapl", "window": "20"}  # the no-repeat signature's input
    assert call.result_values["window"] == 20


def test_weekend_date_snaps_to_previous_session(state):
    call = dg.recompute_vol("AAPL", "2020-03-15", returns=state["returns"])  # a Sunday
    assert call.result_values["date"] == "2020-03-13"


# --------------------------------------------------------------------------
# What each tool measures
# --------------------------------------------------------------------------


def test_compare_to_benchmark_sees_market_wide_vol():
    base = make_panel()
    px = base.adj_close.copy()
    r = np.log(px / px.shift(1))
    shock = np.random.default_rng(9).normal(0, 0.04, 20)
    for t in ("SPY", "AAPL"):  # the last 20 sessions: both much more volatile
        r.iloc[-20:, r.columns.get_loc(t)] = shock
    px = 100 * np.exp(r.fillna(0).cumsum())
    state = make_state(make_panel(px=px, vol=base.volume))

    call = dg.call_tool("compare_to_benchmark", {"ticker": "AAPL", "date": "2020-03-20"}, state)
    v = call.result_values
    assert v["benchmark_elevated"] is True
    assert v["ratio"] == pytest.approx(1.0)  # identical shocks
    assert v["benchmark_vol"] >= dg.ELEVATED_RATIO * v["benchmark_baseline_vol"]

    calm = dg.call_tool("compare_to_benchmark", {"ticker": "AAPL", "date": "2019-06-03"}, state)
    assert calm.result_values["benchmark_elevated"] is False


def test_peer_correlation_breakdown_and_partial_peers():
    base = make_panel()
    px = base.adj_close.copy()
    r = np.log(px / px.shift(1))
    # AAPL decouples from its peers over the last 20 sessions.
    r.iloc[-20:, r.columns.get_loc("AAPL")] = np.random.default_rng(4).normal(0, 0.01, 20)
    px = 100 * np.exp(r.fillna(0).cumsum())
    state = make_state(make_panel(px=px, vol=base.volume), peers=["MSFT", "GOOGL", "CVX"])

    v = dg.call_tool("check_peer_correlation", {"ticker": "AAPL", "window": 20}, state).result_values
    assert v["corr_baseline"] > 0.3
    assert v["delta"] <= -dg.CORR_BREAKDOWN_DROP
    assert v["breakdown"] is True
    assert v["peers_used"] == ["MSFT", "GOOGL"]
    assert v["peers_missing"] == ["CVX"]  # partial peer data is reported, not fatal


def test_recompute_vol_matches_snapshot_vol(state):
    v = dg.recompute_vol("AAPL", "2020-03-20", returns=state["returns"]).result_values
    # The same definition as AssetRisk.vol_20d / vol_60d, so citations agree.
    assert v["vol_20d"] == pytest.approx(annualized_vol(state["returns"]["AAPL"], 20))
    assert v["vol_60d"] == pytest.approx(annualized_vol(state["returns"]["AAPL"], 60))


def test_recompute_vol_one_day_shock_does_not_survive_60d():
    base = make_panel()
    r = np.log(base.adj_close / base.adj_close.shift(1))
    r.iloc[-1, r.columns.get_loc("AAPL")] = -0.06  # one ~5σ down day
    spike = dg.recompute_vol("AAPL", "2020-03-20", returns=r).result_values
    assert spike["ratio_10d"] >= dg.ELEVATED_RATIO
    assert spike["ratio_60d"] < dg.ELEVATED_RATIO
    assert spike["survives_all"] is False

    r2 = np.log(base.adj_close / base.adj_close.shift(1))
    r2.iloc[-60:, r2.columns.get_loc("AAPL")] *= 4  # a sustained regime
    regime = dg.recompute_vol("AAPL", "2020-03-20", returns=r2).result_values
    assert regime["survives_all"] is True


def test_volume_profile_confirms_heavy_volume():
    base = make_panel()
    vol = base.volume.copy()
    vol.loc[pd.Timestamp(DATE), "AAPL"] = 5e6
    panel = make_panel(px=base.adj_close, vol=vol)
    v = dg.check_volume_profile("AAPL", DATE, panel=panel).result_values
    assert v["volume"] == 5e6
    assert v["ratio"] == pytest.approx(5e6 / v["avg_20d"])
    assert v["confirmed"] is True

    thin = dg.check_volume_profile("AAPL", "2020-03-17", panel=panel).result_values
    assert thin["confirmed"] is False


def test_historical_analogs_find_a_planted_episode():
    base = make_panel()
    r = np.log(base.adj_close / base.adj_close.shift(1))
    col = r.columns.get_loc("AAPL")
    episode = np.random.default_rng(1).normal(-0.01, 0.035, 20)  # a sharp selloff
    r.iloc[-20:, col] = episode
    r.iloc[300:320, col] = episode  # the same episode, long before
    r.iloc[320:340, col] = np.random.default_rng(2).normal(0, 0.03, 20)  # vol persisted after it

    v = dg.find_historical_analogs("AAPL", "2020-03-20", 20, returns=r).result_values
    assert v["analog_dates"][0] == r.index[319].date().isoformat()
    assert v["analog_distance"][0] == pytest.approx(0, abs=1e-9)
    assert v["analog_return"][0] == pytest.approx(v["pattern_return"])
    assert v["subsequent_20d_vol"][0] == pytest.approx(r.iloc[320:340, col].std() * np.sqrt(252))
    assert len(v["analog_dates"]) == dg.N_ANALOGS
    assert v["mean_outcome"] == pytest.approx(np.mean(v["subsequent_20d_vol"]))


def test_historical_analogs_no_lookahead_and_no_overlap(state):
    r = state["returns"]
    v = dg.find_historical_analogs("AAPL", DATE, 20, returns=r).result_values

    # Data after the date can't move the result.
    altered = r.copy()
    altered.loc[altered.index > pd.Timestamp(DATE), "AAPL"] = 0.5
    assert dg.find_historical_analogs("AAPL", DATE, 20, returns=altered).result_values == v

    pos = {d.date().isoformat(): i for i, d in enumerate(r["AAPL"].dropna().index)}
    p = pos[DATE]
    ends = sorted(pos[d] for d in v["analog_dates"])
    # Each analog's 20-day aftermath finished before the pattern's window began...
    assert all(e + dg.OUTCOME_DAYS < p - 20 + 1 for e in ends)
    # ...and no two analog windows overlap.
    assert all(b - a >= 20 for a, b in zip(ends, ends[1:]))


def _drawdown_panel(path: np.ndarray) -> MarketPanel:
    base = make_panel()
    px = base.adj_close.copy()
    px.iloc[-len(path) :, px.columns.get_loc("AAPL")] = path
    return make_panel(px=px, vol=base.volume)


def test_drawdown_shock_vs_grind():
    # Flat, then one -20% day, then flat: a shock.
    shock = np.r_[np.full(30, 100.0), np.full(31, 80.0)]
    v = dg.decompose_drawdown("AAPL", 60, panel=_drawdown_panel(shock)).result_values
    assert v["max_dd"] == pytest.approx(0.20)
    assert v["worst_single_day"] == pytest.approx(-0.20)
    assert v["worst_day_share"] == pytest.approx(1.0)
    assert v["shape"] == "shock"
    assert v["duration_days"] == 1

    # Forty small down days: a grind.
    grind = 100 * np.exp(np.r_[np.zeros(11), np.cumsum(np.full(40, -0.005)), np.full(10, -0.2)])
    v = dg.decompose_drawdown("AAPL", 60, panel=_drawdown_panel(grind)).result_values
    assert v["max_dd"] == pytest.approx(1 - np.exp(-0.2))
    assert v["worst_day_share"] == pytest.approx(1 / 40)
    assert v["shape"] == "grind"
    assert v["duration_days"] == 40

    # Every close a new high: no drawdown at all.
    rising = 100 * np.exp(np.cumsum(np.full(61, 0.001)))
    v = dg.decompose_drawdown("AAPL", 60, panel=_drawdown_panel(rising)).result_values
    assert v["shape"] == "none" and v["max_dd"] == 0.0


def test_breach_clustering_counts_runs(state):
    days = state["returns"]["AAPL"].dropna().index
    picked = [days[-30], days[-12], days[-11], days[-10], days[-2]]
    bt = dataclasses.replace(
        state["backtest"]["AAPL"],
        n_breaches=5,
        breach_dates=[d.date() for d in picked],
        independent=False,
        p_value_ind=0.01,
    )
    v = dg.check_breach_clustering("AAPL", backtest={"AAPL": bt}, returns=state["returns"]).result_values
    assert v["max_consecutive"] == 3
    assert v["breaches_last_20d"] == 4
    assert v["clustered"] is True
    assert v["breach_dates"] == [d.date().isoformat() for d in picked]

    # The real backtest's dates line up with its count.
    real = dg.check_breach_clustering("AAPL", backtest=state["backtest"], returns=state["returns"])
    assert len(real.result_values["breach_dates"]) == state["backtest"]["AAPL"].n_breaches


def test_breach_clustering_refuses_a_backtest_without_dates(state):
    bt = dataclasses.replace(state["backtest"]["AAPL"], breach_dates=[])
    call = dg.check_breach_clustering("AAPL", backtest={"AAPL": bt}, returns=state["returns"])
    assert call.error == "data_unavailable"


def test_data_integrity_flags_gaps_zero_volume_and_repeats():
    base = make_panel()
    px, vol = base.adj_close.copy(), base.volume.copy()
    i = px.index.get_loc(pd.Timestamp(DATE))
    col = px.columns.get_loc("AAPL")
    px.iloc[i - 3, col] = np.nan  # a gap
    vol.iloc[i - 1, col] = 0  # a zero-volume day
    px.iloc[i - 6 : i - 3, col] = px.iloc[i - 7, col]  # three repeats of one close
    panel = make_panel(px=px, vol=vol)

    v = dg.check_data_integrity("AAPL", DATE, panel=panel).result_values
    assert v["gaps"] == 1
    assert v["gap_dates"] == [px.index[i - 3].date().isoformat()]
    assert v["zero_volume_days"] == 1
    assert v["repeated_prices"] == 3
    assert v["suspect"] is True

    clean = dg.check_data_integrity("AAPL", DATE, panel=base).result_values
    assert clean["suspect"] is False
    assert clean["n_sessions"] == dg.INTEGRITY_HALF_WIDTH + 1 + 2  # only 2 sessions after DATE
