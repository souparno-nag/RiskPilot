"""T7.2: the eval cases follow eval/README.md (design §14.1).

Every case is a valid portfolio config, the strata have their sizes, the
random stratum is exactly the seed-42 draw, the breach-cluster picks are what
the rule gives on the cached history, and every expected summary is marked
as a draft or reviewed. No network: a fake benchmark probe, cached prices
only (skipped where the cache is absent).
"""

from __future__ import annotations

import datetime as dt
import random
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from riskpilot.adapters import config_loader
from riskpilot.adapters.market_data import DEFAULT_CACHE_DIR
from riskpilot.core.guardrail import EVENT_WORDS

ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = ROOT / "eval" / "cases.yaml"
THRESHOLDS = ROOT / "config" / "thresholds.yaml"
PORTFOLIO = ROOT / "config" / "portfolio.yaml"
STRATA = {"high_vol": 5, "calm": 4, "breach_cluster": 4, "random": 5}
PORTFOLIO_KEYS = ("weights", "lookback_days", "as_of")
HYPOTHESES = {"idiosyncratic", "market_wide", "regime_change", "data_artifact", "inconclusive"}


@pytest.fixture(scope="module")
def cases() -> list[dict]:
    return yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def thresholds() -> dict:
    return yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))


def case_config(case: dict, thresholds: dict) -> config_loader.RiskPilotConfig:
    portfolio = {k: case[k] for k in PORTFOLIO_KEYS}
    return config_loader.build_config(portfolio, thresholds, benchmark_probe=lambda t: True)


def test_eval_cases_pass_config_validation(cases, thresholds):
    """Each case's portfolio section passes the live config's load-time
    validation: weights sum to 1, every holding has a peer_map entry, the
    benchmark is not a holding (§16)."""
    benchmark = thresholds["investigator"]["benchmark_ticker"]
    for case in cases:
        cfg = case_config(case, thresholds)
        assert cfg.portfolio.as_of == case["as_of"], case["id"]
        assert benchmark not in cfg.portfolio_tickers, case["id"]
        assert set(cfg.portfolio_tickers) <= set(cfg.thresholds.investigator.peer_map), case["id"]

    # The validation bites: the earlier draft's benchmark-holding case fails.
    bad = {"weights": {"SPY": 0.5, "AAPL": 0.5}, "lookback_days": 504, "as_of": dt.date(2020, 3, 20)}
    with pytest.raises(config_loader.ConfigError) as err:
        config_loader.build_config(bad, thresholds, benchmark_probe=lambda t: True)
    assert "SPY" in str(err.value)


def test_cases_hold_the_house_portfolio(cases):
    house = yaml.safe_load(PORTFOLIO.read_text(encoding="utf-8"))
    for case in cases:
        assert case["weights"] == house["weights"], case["id"]
        assert case["lookback_days"] == house["lookback_days"], case["id"]


def test_strata_sizes_and_ids(cases):
    assert len(cases) == 18
    ids = [c["id"] for c in cases]
    assert len(set(ids)) == len(ids)
    counts = {s: sum(c["stratum"] == s for c in cases) for s in STRATA}
    assert counts == STRATA
    for c in cases:
        assert c["id"].startswith(c["stratum"] if c["stratum"] != "random" else "random_seed42_"), c["id"]


def test_random_stratum_is_the_seed_42_draw(cases):
    population = [d.date() for d in pd.bdate_range("2012-09-04", "2026-11-30")]
    drawn = random.Random(42).sample(population, 5)
    random_cases = [c for c in cases if c["stratum"] == "random"]
    assert [c["as_of"] for c in random_cases] == drawn
    assert [c["id"] for c in random_cases] == [f"random_seed42_{i:02d}" for i in range(1, 6)]


@pytest.mark.skipif(not (DEFAULT_CACHE_DIR / "NVDA.parquet").exists(), reason="no cached prices")
def test_breach_cluster_cases_follow_the_rule(cases):
    """The breach-cluster cases are exactly the scan's picks on the cached
    history, with the hand-picked cases excluded (eval/README.md)."""
    sys.path.insert(0, str(ROOT / "eval"))
    import select_breach_clusters as scan

    cfg = config_loader.load_config(benchmark_probe=lambda t: True)
    scores = scan.cluster_scores(cfg.portfolio_tickers, cfg.thresholds.backtest_window)
    picks = scan.select(scores, scan.hand_picked_dates(CASES_PATH), n=4, spacing=126)
    chosen = sorted(c["as_of"] for c in cases if c["stratum"] == "breach_cluster")
    assert sorted(p[0] for p in picks) == chosen


def test_every_case_is_reviewed(cases):
    for c in cases:
        assert c["expected_status"] in ("draft", "reviewed"), c["id"]
        assert c["expected"].strip() and c["context"].strip(), c["id"]
        if c["expected_status"] == "reviewed":
            assert "OWNER TO WRITE" not in c["expected"], c["id"]
    # Reviewed 2026-12-06 (eval/README.md "Review"); --live refuses any draft.
    assert all(c["expected_status"] == "reviewed" for c in cases)


_EVENT = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in EVENT_WORDS) + r")\b", re.I)


def test_expected_text_names_no_outside_event(cases):
    """The commentary may not name events (§10.5), so the judged text never
    asks for one; causes live in `context`, which the judge never sees."""
    for c in cases:
        hits = _EVENT.findall(c["expected"])
        assert not hits, (c["id"], hits)
        assert not re.search(r"\d+(?:\.\d+)?\s*%", c["expected"]), c["id"]  # no figures to match


def test_known_answers(cases):
    known = {c["id"]: c["known_answer"] for c in cases if "known_answer" in c}
    assert len(known) == 8
    for cid, k in known.items():
        assert k["hypothesis"] in HYPOTHESES and k["basis"].strip(), cid
        assert "owner to confirm" not in k["basis"], cid  # all accepted (2026-12-06)
        assert k["tickers"] == "any_escalated" or set(k["tickers"]) <= {"AAPL", "MSFT", "NVDA", "JPM", "XOM"}, cid
    assert known["high_vol_2020_03_covid_crash"]["hypothesis"] == "market_wide"
    assert known["high_vol_2018_11_nvda_gap"] == {
        **known["high_vol_2018_11_nvda_gap"], "tickers": ["NVDA"], "hypothesis": "idiosyncratic"
    }
    # Both kinds of answer are represented, so "always market-wide" can't score well.
    assert {k["hypothesis"] for k in known.values()} == {"market_wide", "idiosyncratic"}
