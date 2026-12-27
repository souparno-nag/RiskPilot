"""T6.1: the Commentary Writer (Design §12.2). A scripted fake LLM, no network.

Fixtures reuse the T6.2 guardrail tests' hand-built snapshot and the NVDA
evidence copied from the live T5.3 runs, so the DATA block can be checked
against the guardrail that will read the writer's output.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import replace

import pandas as pd
import pytest
from test_guardrail import NVDA_2020_REASONING, asset, investigation, tool  # T6.2's helpers

from riskpilot.adapters.llm import LLMResponse
from riskpilot.agents import commentary
from riskpilot.core.guardrail import figures, split_sentences, verify_commentary
from riskpilot.models import AnomalyRecord, BacktestResult, PortfolioRisk, RiskSnapshot

TICKERS = ["AAPL", "MSFT", "NVDA"]
LAG = 5


@pytest.fixture
def snapshot():
    corr = pd.DataFrame(
        [[1.0, 0.61, 0.48], [0.61, 1.0, 0.47], [0.48, 0.47, 1.0]], index=TICKERS, columns=TICKERS
    )
    return RiskSnapshot(
        as_of=dt.date(2020, 3, 20),
        per_asset={
            "AAPL": asset("AAPL", var_95=0.0204, var_99=0.033, vol_20d=0.276, vol_60d=0.251,
                          latest_return=0.012, kurt=4.4,
                          change={"vol_20d": 0.021, "vol_60d": 0.008, "var_95": 0.0011, "var_99": 0.002}),
            "MSFT": asset("MSFT", var_95=0.0208, var_99=0.034, vol_20d=0.24, vol_60d=0.226,
                          latest_return=0.004, kurt=2.1,
                          change={"vol_20d": 0.018, "vol_60d": -0.005, "var_95": -0.0012, "var_99": 0.001}),
            "NVDA": asset("NVDA", var_95=0.031, var_99=0.052, vol_20d=1.1933, vol_60d=0.7512,
                          latest_return=-0.0512, kurt=6.8,
                          change={"vol_20d": 0.34, "vol_60d": 0.12, "var_95": 0.0041, "var_99": 0.002}),
        },
        portfolio=PortfolioRisk(
            weights={"AAPL": 0.40, "MSFT": 0.35, "NVDA": 0.25},
            portfolio_var_95=0.0187, portfolio_var_99=0.031, portfolio_var_95_vcv=0.0172,
            vcv_divergence=0.0015, portfolio_vol=0.226, correlation_matrix=corr,
            covariance_matrix=corr * 0.0004, diversification_benefit=0.0058, mean_pairwise_corr=0.52,
            change={"portfolio_var_95": 0.0009, "portfolio_vol": 0.011,
                    "diversification_benefit": -0.0007, "mean_pairwise_corr": 0.06},
        ),
    )  # fmt: skip


def _bt(ticker, n_breaches):
    return BacktestResult(
        ticker=ticker, confidence=0.95, n_days=504, n_breaches=n_breaches, expected_breaches=25.2,
        breach_rate=n_breaches / 504, lr_uc=0.12, p_value_uc=0.73, lr_ind=4.8, p_value_ind=0.0291,
        independent=False, status="miscalibrated", low_power_warning=False, note=None, breach_dates=[],
    )  # fmt: skip


@pytest.fixture
def bt():
    return {"AAPL": _bt("AAPL", 24), "MSFT": _bt("MSFT", 22), "NVDA": _bt("NVDA", 39)}


@pytest.fixture
def anomalies():
    def rec(day, z, agreement="zscore_only", severity="high"):
        return AnomalyRecord("NVDA", dt.date(2020, 3, day), "zscore", "return", -0.2040, z, severity, agreement)

    return [rec(16, -5.2, "both"), rec(12, -4.1), rec(9, -3.6, severity="medium"), rec(18, -3.3, severity="low")]


@pytest.fixture
def nvda():
    """NVDA 2020-03-20 as the live run concluded it, reasoning and all."""
    return investigation(
        "NVDA",
        "market_wide",
        [
            tool("compare_to_benchmark", {"ticker": "NVDA", "date": "2020-03-16"}, {
                "benchmark": "SPY", "benchmark_baseline_vol": 0.10211222295630946,
                "benchmark_elevated": True, "benchmark_return": -0.11588657829824962,
                "benchmark_vol": 0.7829767160783537, "date": "2020-03-16",
                "ratio": 1.5240739955765876, "ticker_return": -0.20397981610993157,
                "ticker_vol": 1.193314452116972,
            }),
            tool("check_peer_correlation", {"ticker": "NVDA", "window": 20}, {
                "breakdown": False, "corr_baseline": 0.6148693928508714,
                "corr_current": 0.9008419831378172, "delta": 0.28597259028694577,
                "peers_used": ["AMD", "INTC", "AVGO"], "peers_missing": [], "window": 20,
            }),
            tool("check_breach_clustering", {"ticker": "NVDA"}, {
                "n_breaches": 39, "expected_breaches": 25.2, "n_days": 504,
                "breach_dates": [f"2020-02-{d:02d}" for d in range(1, 16)],
                "max_consecutive": 3, "breaches_last_20d": 9, "p_value_ind": 0.0291, "clustered": True,
            }),
            replace(
                tool("check_data_integrity", {"ticker": "NVDA", "date": "2020-03-16"}, {
                    "error": "data_unavailable", "message": "no volume for NVDA",
                }),
                error="data_unavailable",
            ),
        ],
        NVDA_2020_REASONING,
    )  # fmt: skip


@pytest.fixture
def data(snapshot, bt, anomalies, nvda):
    return commentary.writer_data(snapshot, bt, anomalies, [nvda], escalated=["NVDA", "MSFT"], top_n=3)


# --------------------------------------------------------------------------
# A scripted fake LLM
# --------------------------------------------------------------------------


GOOD = {
    "portfolio_summary": (
        "Portfolio 95% VaR is 1.87%, in line with the 1.72% parametric estimate. "
        "As mean pairwise correlation rose to 0.52, the diversification benefit fell to 0.58%."
    ),
    "per_asset": {
        "AAPL": "AAPL's 95% VaR is 2.04%, and its 20-day volatility rose to 27.60%.",
        "MSFT": "MSFT's 95% VaR is 2.08%, with 22 breaches against 25.2 expected.",
        "NVDA": (
            "NVDA's investigation found the move market-wide (high confidence). "
            "SPY's 20-day volatility was 78.30% against a 10.21% baseline, and NVDA's "
            "correlation with its peers rose to 0.9008 from 0.6149."
        ),
    },
}


# The prompt's style (§12.2): a few figures per section, each with what it means.
TIGHT = {
    "portfolio_summary": (
        "Portfolio 95% VaR is 1.87%, close to the 1.72% parametric estimate. "
        "Diversification is doing less: the diversification benefit fell to 0.58% as mean "
        "pairwise correlation rose to 0.52. "
        "Every holding's 95% VaR backtest is miscalibrated, with breaches that are not independent."
    ),
    "per_asset": {
        "AAPL": (
            "AAPL's 95% VaR is 2.04%, with 20-day volatility at 27.60%. "
            "Its 24 breaches are close to the 25.2 expected, so the backtest's miscalibration "
            "comes from breaches arriving together rather than from VaR set too low."
        ),
        "MSFT": (
            "MSFT's 95% VaR fell to 2.08%, the lowest-risk reading alongside AAPL's. "
            "Its 22 breaches sit below the 25.2 expected, yet the backtest is miscalibrated: "
            "the breaches are not independent."
        ),
        "NVDA": (
            "NVDA's 95% VaR of 3.10% is the highest in the book. "
            "VaR has understated its losses: 39 breaches against 25.2 expected. "
            "Excess kurtosis of 6.8 means fat tails, so the parametric VaR is the less reliable estimate. "
            "The investigation found the move market-wide (high confidence): SPY's volatility was "
            "78.30% and NVDA's peer correlation rose to 0.9008."
        ),
    },
}

# Live run 1's AAPL section (2026-12-05, 2020-03-20): four sentences, 16 figures.
LIVE_RUN_1_AAPL = (
    "AAPL carries a 25.00% weight with a 95% VaR of 3.22% and 99% VaR of 6.75%, while 20-day "
    "volatility is 101.77% and 60-day volatility is 62.86%. Over the period, 20-day volatility rose "
    "+70.35%, 60-day volatility rose +39.76%, 95% VaR rose +0.60%, and 99% VaR rose +1.86%. The 95% "
    "VaR backtest records 39 breaches against 25.2 expected, a breach rate of 7.74%, with a Kupiec "
    "p-value of 0.008787 and Christoffersen p-value of 0.07431; breaches are independent and the model "
    "is miscalibrated. Three high-severity return anomalies are flagged, including a +8.90% return on "
    "2020-03-02 with a z-score of 4.718."
)


class ScriptedLLM:
    """Replies in order; ``None`` stands for an adapter failure."""

    model = "test/scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def call(self, prompt, *, stage, errors=None):
        self.calls.append((stage, prompt))
        obj = self.replies.pop(0)
        if obj is None:
            if errors is not None:
                errors.append(f"llm stage={stage} failed: HTTP 401")
            return None
        content = obj if isinstance(obj, str) else json.dumps(obj)
        parsed = obj if isinstance(obj, dict) else None
        return LLMResponse(content, parsed, self.model, 1000, 200, 0.1, 1)


def write(llm, data, nvda, errors):
    return commentary.write_commentary(llm, data, investigations=[nvda], direction_lag_days=LAG, errors=errors)


def data_block(prompt: str) -> dict:
    return json.loads(prompt.split("\nDATA\n", 1)[1].split("\n\nESCALATED:")[0])


# --------------------------------------------------------------------------
# DATA block
# --------------------------------------------------------------------------


def test_writer_gets_findings_not_reasoning(data, nvda):
    inv = data["per_asset"]["NVDA"]["investigation"]
    assert set(inv) == {"hypothesis", "confidence", "terminated_by", "evidence"}
    assert (inv["hypothesis"], inv["confidence"], inv["terminated_by"]) == ("market_wide", "high", "concluded")
    assert [e["tool"] for e in inv["evidence"]] == [c.tool for c in nvda.evidence_chain]
    bench = inv["evidence"][0]
    assert bench["args"] == {"ticker": "NVDA", "date": "2020-03-16"}
    assert bench["result"]["benchmark_vol"] == "78.30%" and bench["result"]["ratio"] == 1.524
    assert bench["result"]["benchmark_elevated"] is True and bench["result"]["benchmark"] == "SPY"
    # The live run's reasoning named COVID-19; none of the prose reaches the writer.
    prompt = commentary.render_prompt(data, direction_lag_days=LAG)
    assert "COVID" not in prompt and "turbulence" not in prompt
    assert '"reasoning"' not in prompt and '"result_summary"' not in prompt
    assert "investigation" not in data["per_asset"]["MSFT"]  # escalated, not investigated


def test_error_tool_calls_and_long_lists(snapshot, nvda):
    inv = commentary.writer_data(snapshot, investigations=[nvda])["per_asset"]["NVDA"]["investigation"]
    failed = inv["evidence"][3]
    assert failed["error"] == "data_unavailable" and failed["message"] == "no volume for NVDA"
    assert "result" not in failed
    clustering = inv["evidence"][2]["result"]
    assert clustering["breach_dates"] == [f"2020-02-{d:02d}" for d in range(6, 16)]  # the last 10
    assert (clustering["n_breaches"], clustering["max_consecutive"], clustering["clustered"]) == (39, 3, True)


def test_writer_data_formats(data):
    p, nvda = data["portfolio"], data["per_asset"]["NVDA"]
    assert data["as_of"] == "2020-03-20"
    assert (p["var_95"], p["var_95_parametric"], p["parametric_divergence"]) == ("1.87%", "1.72%", "+0.15%")
    assert p["mean_pairwise_correlation"] == 0.52 and p["pairwise_correlation"]["AAPL-MSFT"] == 0.61
    assert p["change"] == {
        "portfolio_var_95": "+0.09%", "portfolio_vol": "+1.10%",
        "diversification_benefit": "-0.07%", "mean_pairwise_corr": 0.06,
    }  # fmt: skip
    assert (nvda["weight"], nvda["vol_20d"], nvda["latest_return"]) == ("25.00%", "119.33%", "-5.12%")
    assert nvda["change"]["vol_20d"] == "+34.00%" and nvda["n_observations"] == 504
    assert nvda["backtest"]["n_breaches"] == 39 and nvda["backtest"]["christoffersen_p_value"] == 0.0291
    assert nvda["backtest"]["expected_breach_rate"] == "5.00%"
    assert nvda["escalated"] and data["per_asset"]["MSFT"]["escalated"]
    assert not data["per_asset"]["AAPL"]["escalated"]
    # Top anomalies per holding, ranked, capped at top_n.
    assert [a["date"] for a in nvda["top_anomalies"]] == ["2020-03-16", "2020-03-12", "2020-03-09"]
    assert nvda["top_anomalies"][0] == {
        "date": "2020-03-16", "method": "zscore", "metric": "return", "value": "-20.40%",
        "score": -5.2, "severity": "high", "agreement": "both",
    }  # fmt: skip


def test_data_figures_pass_the_guardrail(data, snapshot, bt, anomalies, nvda):
    """Quoting DATA exactly as written verifies: the formats are within tolerance."""
    p = data["portfolio"]
    portfolio = (
        f"Portfolio 95% VaR is {p['var_95']} and 99% VaR is {p['var_99']}, with a parametric VaR of "
        f"{p['var_95_parametric']}. Portfolio volatility is {p['volatility']}. "
        f"The diversification benefit is {p['diversification_benefit']}. "
        f"Mean pairwise correlation is {p['mean_pairwise_correlation']}."
    )
    sections = {"portfolio_summary": portfolio}
    for t, a in data["per_asset"].items():
        b = a["backtest"]
        sections[t] = (
            f"{t}'s 95% VaR is {a['var_95']} and its 99% VaR is {a['var_99']}. "
            f"Its 20-day volatility is {a['vol_20d']}, its 60-day volatility {a['vol_60d']}. "
            f"Its weight is {a['weight']} and its excess kurtosis is {a['excess_kurtosis']}. "
            f"The backtest shows {b['n_breaches']} breaches against {b['expected_breaches']} expected."
        )
    ev = {e["tool"]: e.get("result") for e in data["per_asset"]["NVDA"]["investigation"]["evidence"]}
    b, c = ev["compare_to_benchmark"], ev["check_peer_correlation"]
    sections["NVDA"] += (
        f" The investigation found the move market-wide: SPY's 20-day volatility was "
        f"{b['benchmark_vol']} against a {b['benchmark_baseline_vol']} baseline, NVDA's was "
        f"{b['ratio']}x the benchmark's, and its peer correlation was {c['corr_current']}."
    )
    report = verify_commentary(sections, snapshot, bt, anomalies, investigations=[nvda])
    assert report.passed, [(c.sentence, c.parsed_value, c.status, c.note) for c in report.claims if c.status != "verified"]
    assert report.n_verified >= 30


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------


def test_prompt_carries_the_rules(data):
    prompt = commentary.render_prompt(data, direction_lag_days=LAG)
    assert data_block(prompt) == data
    for rule in (
        "Use ONLY numbers that appear in the DATA block",
        "No investment advice",
        "2–4 sentences per asset",
        f"at most\n  {commentary.MAX_FIGURES} figures in a section",
        "HOW TO WRITE: INTERPRET, DON'T LIST",
        "Do not walk\nthrough DATA field by field",
        "say what they mean for risk",
        "Say a shared finding there, once",
        "It never\n  means naming a cause",
        "at most two figures in a sentence",
        "specific\n  to, broad-based",
        "do not recite the chain",
        "allowed ONLY for a\n  ticker listed under INVESTIGATED",
        "use RELATIONAL language",
        "no news, events, earnings",
        "state the investigation's hypothesis",
        "quote at least one\n  figure",
        "say the investigation was\n  inconclusive",
        "Changes are measured over\n  5 trading days",
    ):
        assert rule in prompt, rule
    assert "ESCALATED: MSFT, NVDA" in prompt  # holdings order
    assert "INVESTIGATED: NVDA (market-wide)" in prompt
    assert "The per_asset keys must be exactly: AAPL, MSFT, NVDA." in prompt
    assert "{" + "data}" not in prompt and "{tickers}" not in prompt  # every placeholder filled


def test_prompt_without_investigations(snapshot):
    prompt = commentary.render_prompt(commentary.writer_data(snapshot), direction_lag_days=LAG)
    assert "ESCALATED: none" in prompt and "INVESTIGATED: none" in prompt


# --------------------------------------------------------------------------
# The call
# --------------------------------------------------------------------------


def test_writer_returns_draft(data, nvda):
    llm, errors = ScriptedLLM(GOOD), []
    draft = write(llm, data, nvda, errors)
    assert errors == [] and len(llm.calls) == 1 and llm.calls[0][0] == "commentary"
    assert draft.portfolio_summary == GOOD["portfolio_summary"]
    assert draft.per_asset == GOOD["per_asset"] and list(draft.per_asset) == TICKERS
    assert (draft.model, draft.prompt_tokens, draft.completion_tokens) == ("test/scripted", 1000, 200)


def test_writer_retries_an_unusable_reply_once(data, nvda):
    missing = {"portfolio_summary": "Portfolio.", "per_asset": {"AAPL": "AAPL."}}
    llm, errors = ScriptedLLM("not json at all", missing), []
    assert write(llm, data, nvda, errors) is None
    assert len(llm.calls) == 2
    retry = llm.calls[1][1]
    assert "YOUR PREVIOUS REPLY WAS REJECTED" in retry and "the reply was not a JSON object" in retry
    assert errors == [
        "commentary: no usable draft after 2 attempts: "
        '"per_asset" needs a non-empty string for MSFT; "per_asset" needs a non-empty string for NVDA'
    ]

    llm, errors = ScriptedLLM(missing, GOOD), []
    draft = write(llm, data, nvda, errors)
    assert draft is not None and errors == []
    assert draft.prompt_tokens == 2000  # both attempts counted


def test_escalated_ticker_must_state_its_hypothesis(data, nvda):
    silent = {**GOOD, "per_asset": {**GOOD["per_asset"], "NVDA": "NVDA's 95% VaR is 3.10%."}}
    llm, errors = ScriptedLLM(silent, GOOD), []
    draft = write(llm, data, nvda, errors)
    assert draft.per_asset["NVDA"] == GOOD["per_asset"]["NVDA"] and errors == []
    assert "the NVDA section must state its investigation's hypothesis (market-wide)" in llm.calls[1][1]

    # Contradicting it is not stating it.
    wrong = {**GOOD, "per_asset": {**GOOD["per_asset"], "NVDA": "The move was idiosyncratic."}}
    llm, errors = ScriptedLLM(wrong, wrong), []
    draft = write(llm, data, nvda, errors)
    # Twice: the draft is kept (the guardrail and reviewer still see it), flagged in errors.
    assert draft is not None and draft.per_asset["NVDA"] == "The move was idiosyncratic."
    assert errors == [
        "commentary: kept a draft with problems: the NVDA section must state its "
        "investigation's hypothesis (market-wide) and cite its evidence"
    ]


def test_inconclusive_must_say_so(snapshot, nvda):
    inconclusive = replace(nvda, hypothesis="inconclusive", confidence="low")
    data = commentary.writer_data(snapshot, investigations=[inconclusive])
    assert "INVESTIGATED: NVDA (inconclusive)" in commentary.render_prompt(data, direction_lag_days=LAG)
    good = {**GOOD, "per_asset": {**GOOD["per_asset"], "NVDA": "NVDA's investigation was inconclusive."}}
    assert commentary.unstated_hypotheses(good["per_asset"], {"NVDA": inconclusive}) == []
    assert commentary.unstated_hypotheses(GOOD["per_asset"], {"NVDA": inconclusive}) != []


def test_adapter_failure_is_not_retried(data, nvda):
    llm, errors = ScriptedLLM(None, GOOD), []
    assert write(llm, data, nvda, errors) is None
    assert len(llm.calls) == 1 and errors == ["llm stage=commentary failed: HTTP 401"]
    # After a usable-but-flawed first draft, a failed retry keeps that draft.
    silent = {**GOOD, "per_asset": {**GOOD["per_asset"], "NVDA": "NVDA's 95% VaR is 3.10%."}}
    llm, errors = ScriptedLLM(silent, None), []
    draft = write(llm, data, nvda, errors)
    assert draft.per_asset["NVDA"] == "NVDA's 95% VaR is 3.10%."
    assert errors[0] == "llm stage=commentary failed: HTTP 401"
    assert errors[1].startswith("commentary: kept a draft with problems: the NVDA section")


def test_extra_sections_are_dropped(data, nvda):
    extra = {**GOOD, "per_asset": {**GOOD["per_asset"], "SPY": "SPY fell."}}
    llm, errors = ScriptedLLM(extra), []
    draft = write(llm, data, nvda, errors)
    assert "SPY" not in draft.per_asset
    assert errors == ["commentary: dropped per_asset entries for non-holdings: SPY"]


def test_good_draft_passes_the_guardrail(data, snapshot, bt, anomalies, nvda):
    """The scripted reply follows the prompt's rules, and the guardrail agrees."""
    draft = write(ScriptedLLM(GOOD), data, nvda, [])
    sections = {"portfolio_summary": draft.portfolio_summary, **draft.per_asset}
    report = verify_commentary(sections, snapshot, bt, anomalies, investigations=[nvda])
    assert report.passed, [(c.sentence, c.status, c.note) for c in report.claims if c.status != "verified"]
    assert re.search(r"market-wide", draft.per_asset["NVDA"])


def test_figures_and_sentences_read_like_the_guardrail():
    text = (
        "AAPL's 95% VaR is 3.22%, and 20-day volatility rose +70.35% to 101.77%. "
        "The backtest shows 39 breaches vs. 25.2 expected on 2020-03-02 (z-score 4.718), "
        "not a COVID-19 story. VaR 99% is 6.75%."
    )
    # Not figures: the 95%/99% labels, the 20-day window, the date, a name.
    assert figures(text) == ["3.22%", "+70.35%", "101.77%", "39", "25.2", "4.718", "6.75%"]
    # Decimals and "vs." don't end a sentence.
    assert len(split_sentences(text)) == 3
    assert len(figures(LIVE_RUN_1_AAPL)) == 16 and len(split_sentences(LIVE_RUN_1_AAPL)) == 4


def test_interpreted_draft_passes_the_guardrail(data, snapshot, bt, anomalies, nvda):
    """The prompt's style (a few figures, each interpreted) stays inside the
    guardrail: relational words only beside data, causal words only for NVDA."""
    llm, errors = ScriptedLLM(TIGHT), []
    draft = write(llm, data, nvda, errors)
    assert errors == [] and len(llm.calls) == 1
    sections = {"portfolio_summary": draft.portfolio_summary, **draft.per_asset}
    assert commentary.length_problems(sections) == []
    for key, text in sections.items():
        assert 2 <= len(split_sentences(text)) <= commentary.MAX_SENTENCES, key
        assert len(figures(text)) <= commentary.MAX_FIGURES, key
    report = verify_commentary(sections, snapshot, bt, anomalies, investigations=[nvda])
    assert report.passed, [(c.sentence, c.status, c.note) for c in report.claims if c.status != "verified"]
    assert report.n_verified >= 15  # the figures that are there are checked, not skipped


def test_writer_limits_section_length(data, nvda):
    """A figure dump, or a section past four sentences, is retried once with
    the problem named; a second one is kept and flagged."""
    five = " ".join(["AAPL's 95% VaR is 2.04%."] * 5)
    dump = {**TIGHT, "per_asset": {**TIGHT["per_asset"], "AAPL": five, "MSFT": LIVE_RUN_1_AAPL}}
    assert commentary.length_problems({"AAPL": five, "MSFT": LIVE_RUN_1_AAPL}) == [
        "the AAPL section has 5 sentences: write 2–4",
        "the MSFT section quotes 16 figures: keep at most 6, the ones that matter, and say what they mean",
    ]
    assert commentary.length_problems({"portfolio_summary": LIVE_RUN_1_AAPL})[0].startswith(
        "the portfolio summary quotes 16 figures"
    )

    llm, errors = ScriptedLLM(dump, TIGHT), []
    draft = write(llm, data, nvda, errors)
    assert errors == [] and len(llm.calls) == 2 and draft.per_asset == TIGHT["per_asset"]
    retry = llm.calls[1][1]
    assert "YOUR PREVIOUS REPLY WAS REJECTED" in retry
    assert "the AAPL section has 5 sentences" in retry and "the MSFT section quotes 16 figures" in retry

    llm, errors = ScriptedLLM(dump, dump), []
    draft = write(llm, data, nvda, errors)
    assert draft is not None and draft.per_asset["MSFT"] == LIVE_RUN_1_AAPL  # kept: the guardrail still checks it
    assert len(errors) == 1 and errors[0].startswith("commentary: kept a draft with problems: the AAPL section has 5")


def test_smoke_script_rebuilds_logged_investigations(tmp_path, nvda):
    """eval/commentary_smoke.py reuses eval/investigator_log.jsonl: the latest
    record per escalated ticker for the date, rebuilt exactly."""
    import importlib.util
    from pathlib import Path

    from riskpilot.adapters.investigation_log import investigation_record

    spec = importlib.util.spec_from_file_location(
        "commentary_smoke", Path(__file__).resolve().parents[1] / "eval" / "commentary_smoke.py"
    )
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    snapshot = type("S", (), {"as_of": dt.date(2020, 3, 20)})()
    older = replace(nvda, hypothesis="inconclusive", terminated_by="error")
    other_day = {"snapshot": type("S", (), {"as_of": dt.date(2018, 11, 16)})()}
    log = tmp_path / "investigator_log.jsonl"
    log.write_text(
        "\n".join(
            json.dumps(investigation_record(p, r))
            for p, r in [({"snapshot": snapshot}, older), ({"snapshot": snapshot}, nvda), (other_day, older)]
        )
        + "\n"
    )
    found = smoke.logged_investigations(dt.date(2020, 3, 20), ["NVDA", "JPM"], log)
    assert list(found) == ["NVDA"] and found["NVDA"] == nvda


def test_writer_data_splits_recent_and_earlier_anomalies(snapshot, anomalies):
    """With the recency cutoff, recent anomalies are apart from dated history,
    so a window-wide 'most severe anomaly' can't read as current on a calm
    day (eval run 20261206T092808Z, finding 2)."""
    data = commentary.writer_data(snapshot, anomalies=anomalies, top_n=3, recent_since=dt.date(2020, 3, 16))
    nvda = data["per_asset"]["NVDA"]
    assert data["recent_since"] == "2020-03-16" and "top_anomalies" not in nvda
    assert [a["date"] for a in nvda["recent_anomalies"]] == ["2020-03-16"]  # the 18th is a weak flag
    assert [a["date"] for a in nvda["earlier_anomalies"]] == ["2020-03-12", "2020-03-09"]
    assert data["per_asset"]["AAPL"]["recent_anomalies"] == []
    prompt = commentary.render_prompt(data, direction_lag_days=LAG)
    assert '"recent_anomalies" lists' in prompt and '"earlier_anomalies" are history' in prompt
    # Without a cutoff, the single ranked list as before.
    assert "top_anomalies" in commentary.writer_data(snapshot, anomalies=anomalies)["per_asset"]["NVDA"]


def test_writer_data_adds_context_and_drops_weak_flags(snapshot, anomalies):
    """Recent context reaches DATA, and a lone low-severity flag isn't news."""
    ctx = {
        "portfolio": {"volatility_level": "low", "market_last_week": "falling"},
        "per_asset": {"NVDA": {"volatility_level": "high", "large_recent_fall": ("2020-03-18", -0.0731)}},
    }
    data = commentary.writer_data(snapshot, anomalies=anomalies, recent_since=dt.date(2020, 3, 16), context=ctx)
    nvda = data["per_asset"]["NVDA"]
    assert data["portfolio"]["market_last_week"] == "falling" and nvda["volatility_level"] == "high"
    assert nvda["large_recent_fall"] == {"date": "2020-03-18", "return": "-7.31%"}
    assert [a["date"] for a in nvda["recent_anomalies"]] == ["2020-03-16"]  # the 18th is low, one detector
