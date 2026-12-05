"""T3.2: escalation eligibility, priority and ranking (Design §11.3). Offline."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from riskpilot.adapters.config_loader import load_config
from riskpilot.core import escalation as esc
from riskpilot.core.anomaly import merge_anomalies
from riskpilot.graph.nodes import select_escalations
from riskpilot.models import AnomalyRecord, BacktestResult

DAYS = pd.bdate_range(end=dt.date(2026, 11, 27), periods=504, name="date")
TODAY = DAYS[-1].date()
PCT = 0.005
MULT = 1.5


@pytest.fixture(scope="module")
def cfg():
    return load_config(benchmark_probe=lambda t: True)


def zrec(ticker, *, day=TODAY, z=4.5, severity="high", agreement="zscore_only", metric="return"):
    return AnomalyRecord(
        ticker=ticker,
        observed_on=day,
        method="zscore",
        metric=metric,
        value=0.1,
        score=z,
        severity=severity,
        agreement=agreement,
    )


def frec(ticker, score, *, day=TODAY):
    return AnomalyRecord(
        ticker=ticker,
        observed_on=day,
        method="iforest",
        metric="multivariate",
        value=-0.05,
        score=score,
        severity="low",
        agreement="iforest_only",
    )


def bt(ticker, *, status="calibrated", n_breaches=25, expected=25.2, independent=True):
    return BacktestResult(
        ticker=ticker,
        confidence=0.95,
        n_days=504,
        n_breaches=n_breaches,
        expected_breaches=expected,
        breach_rate=n_breaches / 504,
        lr_uc=0.0,
        p_value_uc=1.0 if status == "calibrated" else 0.001,
        lr_ind=0.0,
        p_value_ind=1.0 if independent else 0.001,
        independent=independent,
        status=status,
        low_power_warning=False,
        note=None,
        breach_dates=[],
    )


def failing(ticker):
    """Miscalibrated with 1.6× the expected breaches: path (c), and corroboration."""
    return bt(ticker, status="miscalibrated", n_breaches=40, expected=25.0)


# Whole-window isolation scores: lower = more anomalous.
SCORES = pd.Series(np.linspace(-0.80, -0.35, 1000))


def one(ticker, anomalies=(), backtest=None, scores=None, *, recent_since=None):
    return esc.escalation_for(
        ticker,
        anomalies,
        backtest,
        scores,
        recent_since=recent_since or DAYS[-5].date(),
        iforest_percentile=PCT,
        breach_excess_multiple=MULT,
    )


def node_state(anomalies=(), backtest=None, scores=None):
    """The state select_escalations reads: raw records, merged as the merge node does."""
    return {
        "merged_anomalies": merge_anomalies(anomalies),
        "backtest": backtest or {},
        "iforest_scores": scores,
        "returns": pd.DataFrame(index=DAYS),
    }


# --------------------------------------------------------------------------
# Named tests (§15)
# --------------------------------------------------------------------------


def test_escalation_iforest_extreme_path():
    at_03 = float(np.quantile(SCORES, 0.003))
    e = one("NVDA", [frec("NVDA", at_03)], bt("NVDA"), SCORES)
    assert e is not None
    assert e.source == "iforest_extreme"
    assert e.trigger["anomaly"].severity == "low"  # escalates despite the clamp
    assert e.priority == "medium"
    assert e.trigger["iforest_threshold"] == pytest.approx(np.quantile(SCORES, PCT))


def test_escalation_iforest_routine_does_not():
    at_15 = float(np.quantile(SCORES, 0.015))
    assert one("NVDA", [frec("NVDA", at_15)], bt("NVDA"), SCORES) is None


def test_escalation_anomaly_alone_suffices():
    e = one("AAPL", [zrec("AAPL")], bt("AAPL"))  # clean backtest
    assert e is not None
    assert (e.source, e.priority) == ("anomaly_high", "medium")


def test_escalation_backtest_alone_suffices():
    e = one("JPM", [], failing("JPM"))
    assert e is not None
    assert (e.source, e.priority) == ("backtest_failure", "low")
    assert e.trigger["anomaly"] is None


def test_escalation_priority_ordering(cfg):
    # Input order is worst-first, so the result is ranking, not pass-through.
    state = node_state(
        anomalies=[zrec("MSFT", z=4.2), zrec("AAPL", z=4.1)],
        backtest={"JPM": failing("JPM"), "AAPL": failing("AAPL"), "MSFT": bt("MSFT")},
    )
    out = select_escalations(state, cfg)
    assert [(e.ticker, e.priority) for e in out["escalations"]] == [
        ("AAPL", "high"),  # anomaly corroborated by the backtest
        ("MSFT", "medium"),  # anomaly alone
        ("JPM", "low"),  # backtest alone
    ]


def test_escalation_respects_max(cfg):
    assert cfg.thresholds.escalation.max_investigations == 3
    state = node_state(
        anomalies=[zrec("NVDA", z=5.0), zrec("XOM", z=4.5)],
        backtest={
            "AAPL": failing("AAPL"),
            "MSFT": failing("MSFT"),
            "JPM": failing("JPM"),
            "NVDA": bt("NVDA"),
            "XOM": failing("XOM"),
        },
    )
    eligible = esc.eligible_escalations(
        [zrec("NVDA", z=5.0), zrec("XOM", z=4.5)],
        state["backtest"],
        None,
        cfg.portfolio_tickers,
        recent_since=DAYS[-5].date(),
        iforest_percentile=PCT,
        breach_excess_multiple=MULT,
    )
    assert len(eligible) == 5

    out = select_escalations(state, cfg)
    assert [(e.ticker, e.priority) for e in out["escalations"]] == [
        ("XOM", "high"),
        ("NVDA", "medium"),
        ("AAPL", "low"),  # three backtest-only ties: breach ratio, then portfolio order
    ]
    assert out["escalated_tickers"] == ["XOM", "NVDA", "AAPL"]


def test_escalation_ignores_old_anomalies(cfg):
    window = cfg.thresholds.escalation.recency_window_days
    inside, outside = DAYS[-window].date(), DAYS[-window - 1].date()

    out = select_escalations(node_state([zrec("AAPL", day=outside)], {"AAPL": bt("AAPL")}), cfg)
    assert out["escalations"] == []
    out = select_escalations(node_state([zrec("AAPL", day=inside)], {"AAPL": bt("AAPL")}), cfg)
    assert out["escalated_tickers"] == ["AAPL"]

    # Path (b) is filtered the same way; path (c) is window-level and is not.
    extreme = float(SCORES.min())
    old_f = node_state([frec("NVDA", extreme, day=outside)], {}, {"NVDA": SCORES})
    assert select_escalations(old_f, cfg)["escalations"] == []
    assert one("JPM", [zrec("JPM", day=outside)], failing("JPM")).source == "backtest_failure"


def test_context_ticker_cannot_escalate(cfg):
    assert "SPY" in cfg.context_tickers and "GOOGL" in cfg.context_tickers
    extreme = [
        zrec("SPY", z=12.0, agreement="both"),
        frec("GOOGL", float(SCORES.min())),
        zrec("AAPL", z=12.0, agreement="both"),  # control: a holding with the same move
    ]
    state = node_state(
        extreme,
        {"SPY": failing("SPY"), "GOOGL": failing("GOOGL"), "AAPL": bt("AAPL")},
        {"GOOGL": SCORES},
    )
    out = select_escalations(state, cfg)
    assert out["escalated_tickers"] == ["AAPL"]


def test_escalation_pvalue_alone_does_not():
    # Miscalibrated by its p-value, but breaches not above 1.5× expected
    # (here: too few), and no recent anomaly.
    under = bt("XOM", status="miscalibrated", n_breaches=12, expected=25.2)
    at_limit = bt("XOM", status="miscalibrated", n_breaches=36, expected=24.0)  # exactly 1.5×
    assert one("XOM", [], under) is None
    assert one("XOM", [], at_limit) is None


# --------------------------------------------------------------------------
# Supporting tests
# --------------------------------------------------------------------------


def test_clustered_breaches_corroborate():
    clustered = bt("AAPL", independent=False)  # breach count fine, but clustered
    assert one("AAPL", [zrec("AAPL")], clustered).priority == "high"
    # Clustering alone is not path (c).
    assert one("AAPL", [], clustered) is None


def test_only_high_severity_univariate_anomalies_take_path_a():
    assert one("AAPL", [zrec("AAPL", z=3.8, severity="medium")], bt("AAPL")) is None


def test_both_detectors_promote_into_path_a(cfg):
    # A medium z-score day the forest also flags merges to "both" and is
    # promoted to high: path (a).
    raw = [zrec("MSFT", z=3.8, severity="medium"), frec("MSFT", -0.5)]
    out = select_escalations(node_state(raw, {"MSFT": bt("MSFT")}, {"MSFT": SCORES}), cfg)
    [e] = out["escalations"]
    assert e.source == "anomaly_high"
    assert e.trigger["anomaly"].agreement == "both"


def test_path_a_outranks_path_b_at_same_priority():
    a = one("AAPL", [zrec("AAPL", z=4.1)], bt("AAPL"))
    b = one("NVDA", [frec("NVDA", float(SCORES.min()))], bt("NVDA"), SCORES)
    assert a.priority == b.priority == "medium"
    ranked = esc.eligible_escalations(
        [frec("NVDA", float(SCORES.min())), zrec("AAPL", z=4.1)],
        {"AAPL": bt("AAPL"), "NVDA": bt("NVDA")},
        {"NVDA": SCORES},
        ["NVDA", "AAPL"],
        recent_since=DAYS[-5].date(),
        iforest_percentile=PCT,
        breach_excess_multiple=MULT,
    )
    assert [e.ticker for e in ranked] == ["AAPL", "NVDA"]


def test_stronger_anomaly_wins_tie():
    ranked = esc.eligible_escalations(
        [zrec("AAPL", z=4.1), zrec("MSFT", z=-6.0)],
        {},
        None,
        ["AAPL", "MSFT"],
        recent_since=DAYS[-5].date(),
        iforest_percentile=PCT,
        breach_excess_multiple=MULT,
    )
    assert [e.ticker for e in ranked] == ["MSFT", "AAPL"]  # |z| 6 beats 4.1


def test_escalation_iforest_extreme_both_record():
    # The gap: an extreme forest day that z-score also flagged mildly merges
    # as `both`/medium, so path (a) can't take it. Path (b) must, using the
    # forest score for that date rather than the record's z-score.
    scores = pd.Series(np.linspace(-0.70, -0.35, len(DAYS)), index=DAYS)
    scores.iloc[-1] = -0.90  # TODAY is the most extreme forest day
    z, f = zrec("NVDA", z=3.2, severity="low"), frec("NVDA", -0.90)
    merged = merge_anomalies([z, f])
    assert [(r.agreement, r.severity) for r in merged] == [("both", "medium")]

    e = one("NVDA", merged, bt("NVDA"), scores)
    assert e is not None
    assert (e.source, e.trigger["path"]) == ("iforest_extreme", "b")
    assert e.trigger["iforest_score"] == pytest.approx(-0.90)

    # The same `both` record on a routine forest day still doesn't escalate.
    scores.iloc[-1] = float(np.quantile(scores, 0.5))
    assert one("NVDA", merged, bt("NVDA"), scores) is None


def test_path_b_needs_isolation_scores():
    # On a z-score-only run there are no forest scores, so (b) can't fire.
    assert one("NVDA", [frec("NVDA", float(SCORES.min()))], bt("NVDA"), None) is None


def test_trigger_uses_strongest_recent_record():
    e = one("AAPL", [zrec("AAPL", z=4.2), zrec("AAPL", z=-7.0, day=DAYS[-2].date())], None)
    assert e.trigger["anomaly"].score == -7.0


def test_recency_cutoff_counts_trading_days():
    days = pd.DatetimeIndex(["2020-03-16", "2020-03-17", "2020-03-19", "2020-03-20"])
    assert esc.recency_cutoff(days, 3) == dt.date(2020, 3, 17)  # skips the missing 18th
    assert esc.recency_cutoff(days, 10) == dt.date(2020, 3, 16)
    with pytest.raises(ValueError):
        esc.recency_cutoff(days, 0)


def test_select_escalations_requires_merged_anomalies(cfg):
    # Missing key = wiring bug. Treating it as empty silently escalated on
    # backtests only (seen in eval/escalation_check.py after T3.3).
    state = node_state([], {t: bt(t) for t in cfg.portfolio_tickers})
    del state["merged_anomalies"]
    with pytest.raises(KeyError, match="merged_anomalies"):
        select_escalations(state, cfg)


def test_nothing_eligible_writes_empty_lists(cfg):
    out = select_escalations(node_state([], {t: bt(t) for t in cfg.portfolio_tickers}), cfg)
    assert out == {"escalations": [], "escalated_tickers": []}
