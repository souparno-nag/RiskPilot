"""T6.5: the guardrail still passes the live drafts it passed before.

The stored dashboard runs (``runs/``) and the T6.3 planted-error base draft,
against the figures of their dates. ``tests/fixtures/live_drafts.json`` holds
those figures, frozen from the deterministic pipeline on cached prices
(2026-12-26; anomalies merged, breach dates left out), and the base draft with
the investigations it was written from (its source, eval/commentary_smoke.jsonl,
is not committed). No network, no LLM.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from riskpilot.adapters import run_store
from riskpilot.core.guardrail import verify_commentary
from riskpilot.models import AnomalyRecord, AssetRisk, BacktestResult, PortfolioRisk, RiskSnapshot

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests" / "fixtures" / "live_drafts.json").read_text(encoding="utf-8"))

# The reviewer's added sentence, which fails check 4 as it should (T7.1).
PRONOUN_SENTENCE = (
    "This came alongside portfolio volatility of 29.78%, which rose with a change of +7.58%."
)
RUNS = {
    "2020-03-09_20261206T081044Z": [],
    "2020-03-16_20261206T081249Z": [PRONOUN_SENTENCE],
    "2020-03-20_20261206T081427Z": [],
    "2020-03-20_20261206T140425Z": [],
}


def verify(as_of: str, sections, investigations):
    d = FIXTURE["dates"][as_of]
    corr = pd.DataFrame(d["portfolio"]["correlation_matrix"])
    snapshot = RiskSnapshot(
        as_of=dt.date.fromisoformat(as_of),
        per_asset={t: AssetRisk(**a) for t, a in d["per_asset"].items()},
        portfolio=PortfolioRisk(**{**d["portfolio"], "correlation_matrix": corr, "covariance_matrix": corr}),
    )
    backtest = {t: BacktestResult(**b) for t, b in d["backtest"].items()}
    anomalies = [
        AnomalyRecord(**{**a, "observed_on": dt.date.fromisoformat(a["observed_on"])}) for a in d["anomalies"]
    ]
    return verify_commentary(sections, snapshot, backtest, anomalies, investigations=investigations)


def failed(report) -> list[str]:
    return [c.sentence for c in report.claims if c.status != "verified"]


@pytest.mark.parametrize("name", RUNS)
@pytest.mark.parametrize("which", ["final", "draft"])
def test_stored_runs(name, which):
    run = run_store.load(ROOT / "runs" / f"{name}.json")
    if which == "final":
        sections, expected = run.final_commentary, RUNS[name]
    else:  # the writer's text, without the reviewer's sentence
        sections = {"portfolio_summary": run.draft.portfolio_summary, **run.draft.per_asset}
        expected = []
    report = verify(run.as_of.isoformat(), sections, run.investigations)
    assert failed(report) == expected
    assert report.n_verified >= 30


def test_planted_error_base_draft():
    base = FIXTURE["planted_base"]
    investigations = [run_store._investigation(i) for i in base["investigations"]]
    report = verify(base["as_of"], base["sections"], investigations)
    assert failed(report) == [] and report.n_verified == 33


def test_listed_figures_match_their_own_holding():
    """Two stored sentences that passed only by matching another field: the
    36 breaches as XOM's +36% volatility change, the p-values as XOM's Kupiec."""
    for name, expected in (
        ("2020-03-09_20261206T081044Z", {36.0: "NVDA.backtest.n_breaches"}),
        ("2020-03-20_20261206T140425Z", {0.0177: "MSFT.backtest.p_value_ind", 0.0293: "NVDA.backtest.p_value_ind"}),
    ):
        run = run_store.load(ROOT / "runs" / f"{name}.json")
        report = verify(run.as_of.isoformat(), run.final_commentary, run.investigations)
        matched = {round(c.parsed_value, 4): c.matched_field for c in report.claims if c.parsed_value is not None}
        assert {k: matched[k] for k in expected} == expected
