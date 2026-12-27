"""T4.3: guardrail checks 1–3 (Design §10.5). Hand-written commentary, no LLM."""

from __future__ import annotations

import dataclasses
import datetime as dt

import pandas as pd
import pytest

from riskpilot.core.guardrail import evidence_facts, ground_truth, verify_commentary
from riskpilot.models import (
    AnomalyRecord,
    AssetRisk,
    BacktestResult,
    InvestigationResult,
    PortfolioRisk,
    RiskSnapshot,
    ToolCall,
)

TICKERS = ["AAPL", "MSFT", "NVDA"]


def asset(ticker, *, var_95, var_99, vol_20d, vol_60d, latest_return, kurt, change):
    return AssetRisk(
        ticker=ticker,
        var_95=var_95,
        var_99=var_99,
        vol_20d=vol_20d,
        vol_60d=vol_60d,
        latest_return=latest_return,
        n_observations=504,
        excess_kurtosis=kurt,
        change=change,
    )


def backtest(ticker, n_breaches, expected=25.2):
    return BacktestResult(
        ticker=ticker,
        confidence=0.95,
        n_days=504,
        n_breaches=n_breaches,
        expected_breaches=expected,
        breach_rate=n_breaches / 504,
        lr_uc=0.12,
        p_value_uc=0.73,
        lr_ind=1.9,
        p_value_ind=0.17,
        independent=True,
        status="calibrated",
        low_power_warning=False,
        note=None,
        breach_dates=[],
    )


@pytest.fixture
def snapshot():
    corr = pd.DataFrame(
        [[1.0, 0.61, 0.48], [0.61, 1.0, 0.47], [0.48, 0.47, 1.0]], index=TICKERS, columns=TICKERS
    )
    return RiskSnapshot(
        as_of=dt.date(2020, 3, 20),
        per_asset={
            "AAPL": asset(
                "AAPL", var_95=0.0204, var_99=0.033, vol_20d=0.276, vol_60d=0.251,
                latest_return=0.012, kurt=4.4,
                change={"vol_20d": 0.021, "vol_60d": 0.008, "var_95": 0.0011, "var_99": 0.002},
            ),
            "MSFT": asset(
                "MSFT", var_95=0.0208, var_99=0.034, vol_20d=0.24, vol_60d=0.226,
                latest_return=0.004, kurt=2.1,
                change={"vol_20d": 0.018, "vol_60d": -0.005, "var_95": -0.0012, "var_99": 0.001},
            ),
            "NVDA": asset(
                "NVDA", var_95=0.031, var_99=0.052, vol_20d=0.4213, vol_60d=0.385,
                latest_return=-0.0512, kurt=6.8,
                change={"vol_20d": -0.034, "vol_60d": 0.012, "var_95": 0.0041, "var_99": 0.002},
            ),
        },  # fmt: skip
        portfolio=PortfolioRisk(
            weights={"AAPL": 0.40, "MSFT": 0.35, "NVDA": 0.25},
            portfolio_var_95=0.0187,
            portfolio_var_99=0.031,
            portfolio_var_95_vcv=0.0172,
            vcv_divergence=0.0015,
            portfolio_vol=0.226,
            correlation_matrix=corr,
            covariance_matrix=corr * 0.0004,
            diversification_benefit=0.0058,
            mean_pairwise_corr=0.52,
            change={
                "portfolio_var_95": 0.0009,
                "portfolio_vol": 0.011,
                "diversification_benefit": -0.0007,
                "mean_pairwise_corr": 0.06,
            },
        ),
    )


@pytest.fixture
def bt():
    return {"AAPL": backtest("AAPL", 24), "MSFT": backtest("MSFT", 22), "NVDA": backtest("NVDA", 27)}


@pytest.fixture
def check(snapshot, bt):
    def run(text, anomalies=()):
        return verify_commentary(text, snapshot, bt, anomalies)

    return run


def statuses(report):
    return [c.status for c in report.claims]


def only(report):
    assert len(report.claims) == 1, report.claims
    return report.claims[0]


# --------------------------------------------------------------------------
# Named tests (tasks.md T4.3, design §15)
# --------------------------------------------------------------------------


def test_guardrail_catches_fabrication(check):
    bad = check("NVDA's 95% VaR is 3.7%.")
    assert only(bad).status == "unverified_number"
    assert only(bad).parsed_value == pytest.approx(0.037)
    assert bad.n_unverified_number == 1 and not bad.passed

    good = check("NVDA's 95% VaR is 3.1%.")
    assert only(good).status == "verified"
    assert only(good).matched_field == "NVDA.var_95"
    assert good.passed


def test_guardrail_catches_fabricated_breach_count(check):
    bad = check("NVDA recorded 41 breaches against 25.2 expected, and its 20-day volatility is 42.1%.")
    by_value = {round(c.parsed_value, 6): c for c in bad.claims}
    assert by_value[41].status == "unverified_number"
    assert by_value[41].metric == "n_breaches"
    assert by_value[25.2].status == "verified"  # expected_breaches, within tolerance
    assert by_value[0.421].status == "verified"
    assert 20 not in by_value  # the "20" in "20-day volatility" is a window, not a claim
    assert not bad.passed

    good = check("NVDA recorded 27 breaches against 25.2 expected, and its 20-day volatility is 42.1%.")
    assert good.passed, good.claims
    assert {c.matched_field for c in good.claims} == {
        "NVDA.backtest.n_breaches",
        "NVDA.backtest.expected_breaches",
        "NVDA.vol_20d",
    }

    # A count is exact: 28 is within 1.1% of 27.7, but no rounding applies to counts.
    assert only(check("NVDA recorded 28 breaches.")).status == "unverified_number"
    # A window-sized count is still checked: 20 is a window length, "20 breaches" isn't one.
    assert only(check("NVDA recorded 20 breaches.")).status == "unverified_number"


def test_guardrail_tolerates_rounding(check):
    c = only(check("NVDA's 20-day volatility is 42%."))  # truth 0.4213
    assert c.status == "verified"
    assert c.matched_field == "NVDA.vol_20d"
    assert only(check("NVDA's 20-day volatility is 42.1%.")).status == "verified"
    # 1% relative at this size is ±0.0042: 43% is a different number.
    assert only(check("NVDA's 20-day volatility is 43%.")).status == "unverified_number"


def test_guardrail_tolerance_small_magnitude(check):
    # MSFT VaR 0.0208: "2.1%" is a correct rounding, "2.9%" is not.
    assert only(check("MSFT's 95% VaR is 2.1%.")).status == "verified"
    assert only(check("MSFT's 95% VaR is 2.9%.")).status == "unverified_number"
    # AAPL VaR 0.0204: "2.0%" is 0.0004 off. A purely relative 1% band (±0.0002)
    # rejects it; the 0.0005 floor accepts it. "2.1%" (0.0006 off) is not AAPL's,
    # and as it is MSFT's VaR, it is misattributed.
    assert only(check("AAPL's 95% VaR is 2.0%.")).status == "verified"
    assert only(check("AAPL's 95% VaR is 2.1%.")).status == "wrong_asset"
    assert only(check("AAPL's 95% VaR is 1.6%.")).status == "unverified_number"


def test_guardrail_catches_misattribution(check):
    c = only(check("MSFT's 95% VaR is 3.1%."))  # 3.1% is NVDA's
    assert c.status == "wrong_asset"
    assert c.asset == "MSFT"
    assert c.matched_field == "NVDA.var_95"

    # The portfolio's figure attributed to a holding is misattributed too.
    assert only(check("NVDA's VaR is 1.87%.")).status == "wrong_asset"
    # And another holding's breach count.
    assert only(check("MSFT recorded 27 breaches.")).status == "wrong_asset"
    report = check("MSFT's 95% VaR is 3.1%.")
    assert report.n_wrong_asset == 1 and not report.passed


def test_guardrail_catches_reversed_direction(check):
    bad = only(check("NVDA's 20-day volatility rose this month."))  # change -0.034
    assert bad.status == "wrong_direction"
    assert bad.stated_direction == "up"
    assert bad.metric == "vol_20d"
    assert bad.matched_field == "NVDA.change.vol_20d"

    assert only(check("NVDA's 20-day volatility fell this month.")).status == "verified"
    assert only(check("NVDA's 20-day volatility eased.")).status == "verified"
    # With a figure in the same clause, one claim carries both checks.
    merged = only(check("NVDA's 20-day volatility climbed to 42.1%."))
    assert (merged.status, merged.stated_direction, merged.parsed_value) == (
        "wrong_direction",
        "up",
        pytest.approx(0.421),
    )
    report = check("NVDA's 20-day volatility rose.")
    assert report.n_wrong_direction == 1 and not report.passed


# --------------------------------------------------------------------------
# Numbers: scales, signs, the ignore-list
# --------------------------------------------------------------------------


def test_ignore_list_dates_years_windows_labels(check):
    text = (
        "As of 2020-03-20 (March 20, 2020), NVDA's 95% VaR is 3.1% and its "
        "99% VaR is 5.2%, measured at 95% confidence over the last 504 days, "
        "with 60-day volatility annualized by 252 trading days and 5 sessions of history in 2020."
    )
    report = check(text)
    assert report.passed, report.claims
    assert sorted(c.parsed_value for c in report.claims) == pytest.approx([0.031, 0.052])


def test_confidence_label_sets_the_var_level(check):
    assert only(check("At the 99% level, portfolio VaR is 3.1%.")).matched_field == "portfolio.portfolio_var_99"
    assert only(check("At the 99% level, portfolio VaR is 1.87%.")).status == "unverified_number"
    assert only(check("Portfolio VaR is 1.87%.")).matched_field == "portfolio.portfolio_var_95"


def test_count_nouns_are_checked_even_when_windowlike(check):
    assert only(check("NVDA has 504 observations.")).status == "verified"
    assert only(check("NVDA has 504 test days.")).status == "verified"
    assert only(check("NVDA has 500 test days.")).status == "unverified_number"


def test_bare_numbers_try_both_scales_and_signs(check):
    assert only(check("The mean pairwise correlation is 0.52.")).status == "verified"
    assert only(check("The mean pairwise correlation is 52%.")).status == "verified"
    assert only(check("NVDA's excess kurtosis is 6.8.")).status == "verified"
    # Magnitude only, unless a sign is written.
    assert only(check("NVDA's latest return was a 5.1% loss.")).status == "verified"
    assert only(check("NVDA's latest return was -5.1%.")).status == "verified"
    assert only(check("NVDA's latest return was +5.1%.")).status == "unverified_number"


def test_changes_are_citable(check):
    # The writer's DATA block carries `change`; citing it is citing data.
    c = check("NVDA's 20-day volatility fell 3.4 points.")
    assert only(c).status == "verified"
    assert only(c).matched_field == "NVDA.change.vol_20d"


def test_value_on_the_wrong_metric_is_unverified(check):
    # 25% is NVDA's weight, not its VaR.
    assert only(check("NVDA's 95% VaR is 25%.")).status == "unverified_number"
    assert only(check("NVDA's portfolio weight is 25%.")).status == "verified"


def test_derived_figures_are_unverified(check):
    # A prior level (3.1% - 0.41%) is the writer's arithmetic, not data.
    report = check("NVDA's 95% VaR rose from 2.69% to 3.1%.")
    assert statuses(report).count("unverified_number") == 1
    assert not report.passed


def test_anomaly_figures_are_citable(check):
    rec = AnomalyRecord(
        ticker="NVDA",
        observed_on=dt.date(2020, 3, 18),
        method="zscore",
        metric="return",
        value=-0.0912,
        score=-4.6,
        severity="high",
        agreement="both",
    )
    report = check("NVDA's return of -9.1% on 2020-03-18 was a 4.6σ move.", [rec])
    assert report.passed, report.claims
    assert {c.matched_field for c in report.claims} == {
        "NVDA.anomalies[2020-03-18/zscore/return].value",
        "NVDA.anomalies[2020-03-18/zscore/return].score",
    }


# --------------------------------------------------------------------------
# Attribution
# --------------------------------------------------------------------------


def test_section_ticker_carries_over(check):
    assert check({"NVDA": "Its 95% VaR is 3.1%."}).passed
    report = check({"MSFT": "Its 95% VaR is 3.1%."})
    assert only(report).status == "wrong_asset"
    assert only(report).asset == "MSFT"
    # A named ticker beats the section's.
    assert check({"MSFT": "For comparison, NVDA's 95% VaR is 3.1%."}).passed


def test_nearest_asset_in_clause_wins(check):
    report = check("NVDA's 95% VaR is 3.1%, versus 2.1% for MSFT, while the portfolio's is 1.87%.")
    assert report.passed, report.claims
    assert [c.asset for c in report.claims] == ["NVDA", "MSFT", None]


def test_portfolio_only_metric_is_portfolio_level(check):
    # Diversification benefit exists only for the portfolio, even in a holding's section.
    assert check({"NVDA": "The diversification benefit is 0.58%."}).passed


def test_per_asset_metric_without_ticker_is_unattributable(check):
    c = only(check("The highest excess kurtosis in the book is 6.8."))
    assert (c.status, c.asset) == ("verified", None)
    assert only(check("The highest excess kurtosis in the book is 9.9.")).status == "unverified_number"


# --------------------------------------------------------------------------
# Direction
# --------------------------------------------------------------------------


def test_portfolio_relational_directions(check):
    # div. benefit change -0.0007, mean correlation change +0.06
    ok = check("Diversification benefit fell as pairwise correlations rose.")
    assert ok.passed, ok.claims
    directions = [c for c in ok.claims if c.stated_direction]  # check 4 adds a relational claim
    assert [(c.metric, c.stated_direction) for c in directions] == [
        ("diversification_benefit", "down"),
        ("mean_pairwise_corr", "up"),
    ]
    flipped = check("Diversification benefit widened as pairwise correlations eased.")
    assert flipped.n_wrong_direction == 2


def test_generic_volatility_means_20d(check):
    # NVDA: vol_20d fell, vol_60d rose.
    assert only(check("NVDA's volatility declined.")).status == "verified"
    assert only(check("NVDA's 60-day volatility increased.")).status == "verified"
    assert only(check("Portfolio volatility rose.")).status == "verified"  # portfolio_vol +0.011


def test_unverifiable_directions_are_not_claims(check):
    assert check("NVDA's VaR breaches jumped.").claims == []  # breaches have no change entry
    assert check("NVDA's volatility did not rise.").claims == []  # negated
    assert check("Markets were calm.").claims == []


# --------------------------------------------------------------------------
# A whole report
# --------------------------------------------------------------------------


def test_realistic_commentary_passes_and_one_slip_fails(check):
    sections = {
        "portfolio_summary": (
            "Portfolio 95% VaR is 1.87% (parametric 1.72%), and portfolio volatility rose to 22.6%. "
            "Diversification benefit fell to 0.58% as mean pairwise correlation rose to 0.52."
        ),
        "NVDA": (
            "NVDA carries the highest risk in the book: 95% VaR of 3.1% and 99% VaR of 5.2%. "
            "Its 20-day volatility eased to 42.1% vs. 38.5% over 60 days. "
            "The backtest shows 27 breaches against 25.2 expected over 504 test days."
        ),
        "MSFT": "MSFT's 95% VaR is 2.1%, and its 20-day volatility rose to 24%.",
    }
    report = check(sections)
    assert report.passed, [c for c in report.claims if c.status != "verified"]
    assert report.n_verified == len(report.claims) >= 13

    slipped = dict(sections, MSFT="MSFT's 95% VaR is 2.1%, and its 20-day volatility fell to 24%.")
    report = check(slipped)
    assert not report.passed
    assert report.n_wrong_direction == 1
    assert report.n_unsupported_causal == report.n_uncited_evidence == 0


def test_ground_truth_skips_non_finite(snapshot):
    snap = RiskSnapshot(
        as_of=snapshot.as_of,
        per_asset={
            "NVDA": AssetRisk(**{**snapshot.per_asset["NVDA"].__dict__, "var_99": float("nan")})
        },
        portfolio=snapshot.portfolio,
    )
    assert "NVDA.var_99" not in {f.path for f in ground_truth(snap)}


# --------------------------------------------------------------------------
# T6.2: checks 4-5 (causal claims, evidence citations)
# --------------------------------------------------------------------------
# Evidence values are from the user's live T5.3 runs (eval/investigator_log.jsonl):
# NVDA 2020-03-20 concluded market_wide, NVDA 2018-11-16 held idiosyncratic.
# Both 2020 reasonings named COVID-19, which no tool returned.


def tool(name, args, values):
    return ToolCall(
        tool=name, args=args, result_summary="", result_values=values,
        changed_hypothesis=None, error=None,
    )  # fmt: skip


def investigation(ticker, hypothesis, chain, reasoning=""):
    return InvestigationResult(
        ticker=ticker, hypothesis=hypothesis, confidence="high", evidence_chain=chain,
        reasoning=reasoning, n_iterations=len(chain), terminated_by="concluded", model="fake",
    )  # fmt: skip


NVDA_2020_REASONING = (  # verbatim from the live run
    "NVDA vol was elevated at all windows (10d/20d/60d), but the benchmark's extreme vol surge "
    "and the peer correlation increase indicate the driver was broad market turbulence "
    "(COVID-19 crash), not a structural regime change specific to NVDA."
)


@pytest.fixture
def nvda_market_wide():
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
                "corr_current_by_peer": [0.9164957525481129, 0.9107507331529922, 0.8752794637123462],
            }),
            tool("recompute_vol", {"ticker": "NVDA", "date": "2020-03-16"}, {
                "vol_10d": 1.5019221288131392, "vol_20d": 1.193314452116972,
                "vol_60d": 0.7512193518963541, "ratio_20d": 3.5368282640362936,
                "survives_all": True,
            }),
        ],
        NVDA_2020_REASONING,
    )  # fmt: skip


@pytest.fixture
def nvda_idiosyncratic():
    return investigation(
        "NVDA",
        "idiosyncratic",
        [
            tool("compare_to_benchmark", {"ticker": "NVDA", "date": "2018-11-16"}, {
                "benchmark": "SPY", "benchmark_return": 0.002597284847493474,
                "benchmark_vol": 0.2081438713267745, "ratio": 4.986516347518325,
                "ticker_return": -0.20771186074886525, "ticker_vol": 1.0379128170067118,
            }),
            tool("check_volume_profile", {"ticker": "NVDA", "date": "2018-11-16"}, {
                "avg_20d": 607800600.0, "confirmed": True, "ratio": 3.230533171569755,
                "volume": 1963520000.0,
            }),
        ],
    )  # fmt: skip


@pytest.fixture
def check_with(snapshot, bt):
    def run(text, *investigations):
        return verify_commentary(text, snapshot, bt, investigations=list(investigations))

    return run


def causal(report):
    """The check-4 claims: no figure, no direction, a note."""
    return [c for c in report.claims if c.parsed_value is None and c.stated_direction is None]


def test_guardrail_catches_external_causal(check_with, nvda_market_wide):
    # The design's example: an outside cause with no investigation anywhere.
    fed = check_with("Portfolio volatility rose due to the Fed decision.")
    (c,) = causal(fed)
    assert c.status == "unsupported_causal" and "Fed" in c.note
    assert fed.n_unsupported_causal == 1 and not fed.passed

    # COVID-19, as the Investigator named it in the live runs. NVDA's investigation
    # did find market_wide and the sentence cites its evidence, so only the outside
    # event fails: no tool returned it, and the reasoning is not a data source.
    covid = check_with(
        {"NVDA": "NVDA's 20.4% drop on 2020-03-16 was market-wide, driven by the COVID-19 crash, "
                 "as SPY fell 11.6% the same day."},
        nvda_market_wide,
    )  # fmt: skip
    (c,) = causal(covid)
    assert (c.status, c.asset) == ("unsupported_causal", "NVDA")
    assert "COVID-19" in c.note
    assert covid.n_unsupported_causal == 1 and not covid.passed
    assert all(c.status == "verified" for c in covid.claims if c.parsed_value is not None)
    assert 19 not in [round(c.parsed_value or 0) for c in covid.claims]  # a name, not a figure

    # The same sentence without the event passes.
    clean = check_with(
        {"NVDA": "NVDA's 20.4% drop on 2020-03-16 was market-wide, as SPY fell 11.6% the same day."},
        nvda_market_wide,
    )
    assert clean.passed, clean.claims

    # Copying the Investigator's reasoning into the commentary fails too.
    copied = check_with({"NVDA": NVDA_2020_REASONING}, nvda_market_wide)
    assert copied.n_unsupported_causal == 1
    assert "COVID-19" in causal(copied)[0].note

    # An outside event fails in either category, and with no marker at all.
    for sentence in (
        "NVDA's 20-day volatility eased alongside the covid sell-off.",  # relational
        "NVDA's 20-day volatility eased because of pandemic lockdowns.",  # explanatory
        "NVDA's 20-day volatility eased after its earnings.",  # no marker
        "Portfolio VaR rose in the COVID-19 crash.",
    ):
        report = check_with(sentence, nvda_market_wide)
        assert report.n_unsupported_causal == 1, sentence


def test_guardrail_allows_investigated_causal(check_with, nvda_market_wide):
    text = {
        "NVDA": (
            "NVDA's 20.4% drop on 2020-03-16 was market-wide, as SPY fell 11.6% the same day "
            "and NVDA's correlation with its peers rose to 0.90 from 0.61. "
            "SPY's 20-day volatility was 78.3% against a 10.2% baseline."
        )
    }
    report = check_with(text, nvda_market_wide)
    assert report.passed, [c for c in report.claims if c.status != "verified"]
    (c,) = causal(report)
    assert (c.status, c.asset, c.matched_field) == ("verified", "NVDA", "NVDA.investigation.hypothesis")
    # Every figure traces to a tool result (check 5).
    fields = {c.matched_field for c in report.claims if c.parsed_value is not None}
    assert fields == {
        "NVDA.evidence[0].compare_to_benchmark.ticker_return",
        "NVDA.evidence[0].compare_to_benchmark.benchmark_return",
        "NVDA.evidence[1].check_peer_correlation.corr_current",
        "NVDA.evidence[1].check_peer_correlation.corr_baseline",
        "NVDA.evidence[0].compare_to_benchmark.benchmark_vol",
        "NVDA.evidence[0].compare_to_benchmark.benchmark_baseline_vol",
    }
    # Denying the other hypotheses is fine; the reasoning's "rather than" form too.
    assert check_with(
        {"NVDA": "The move looks market-wide rather than idiosyncratic: SPY fell 11.6% the same day."},
        nvda_market_wide,
    ).passed


def test_explanatory_needs_hypothesis_and_evidence(check_with, nvda_market_wide):
    # Without an investigation: explanatory language fails, for a holding or the portfolio.
    for text in (
        {"MSFT": "MSFT's 20-day volatility rose to 24%, driven by market-wide selling."},
        "Portfolio VaR rose to 1.87%, driven by NVDA.",
    ):
        report = check_with(text, nvda_market_wide)
        assert report.n_unsupported_causal == 1, text
        assert "no investigation" in causal(report)[0].note
    # With one, but stating no hypothesis.
    report = check_with({"NVDA": "The drop was driven by a 11.6% fall in SPY."}, nvda_market_wide)
    assert "without stating the hypothesis" in causal(report)[0].note
    # With one and the right hypothesis, but no figure from the evidence chain.
    report = check_with({"NVDA": "The move was market-wide."}, nvda_market_wide)
    assert "cites no figure" in causal(report)[0].note
    # Citing it in another sentence of the same section is enough.
    assert check_with(
        {"NVDA": "The move was market-wide. SPY fell 11.6% the same day."}, nvda_market_wide
    ).passed
    # An inconclusive investigation supports no cause, but saying so passes.
    inconclusive = investigation("NVDA", "inconclusive", nvda_market_wide.evidence_chain)
    assert not check_with({"NVDA": "The drop was market-wide; SPY fell 11.6%."}, inconclusive).passed
    assert check_with(
        {"NVDA": "The investigation could not tell whether the move was market-wide."}, inconclusive
    ).passed


def test_guardrail_catches_contradicting_causal(check_with, nvda_idiosyncratic):
    report = check_with(
        {"NVDA": "NVDA's 20.8% drop was driven by sector-wide selling, "
                 "with volume at 3.23x its 20-day average."},  # fmt: skip
        nvda_idiosyncratic,
    )
    (c,) = causal(report)
    assert c.status == "unsupported_causal"
    assert c.note == "says market_wide; NVDA's investigation found idiosyncratic"
    assert report.n_unsupported_causal == 1 and not report.passed
    # Denying the investigation's own finding contradicts it too.
    report = check_with({"NVDA": "The drop was not idiosyncratic: SPY rose 0.3%."}, nvda_idiosyncratic)
    assert "says not idiosyncratic" in causal(report)[0].note

    good = check_with(
        {"NVDA": "NVDA's 20.8% drop looks idiosyncratic: SPY rose 0.3% the same day "
                 "while volume ran at 3.23x its 20-day average."},
        nvda_idiosyncratic,
    )  # fmt: skip
    assert good.passed, [c for c in good.claims if c.status != "verified"]


def test_guardrail_catches_uncited_evidence(check_with, nvda_market_wide):
    # The live runs' reasoning said "SPY vol is 7.7x its baseline". 7.7 is the
    # model's own arithmetic (0.783 / 0.102): no tool returned it.
    report = check_with(
        {"NVDA": "The move looks market-wide: SPY's 20-day volatility was 7.7x its baseline."},
        nvda_market_wide,
    )
    bad = [c for c in report.claims if c.status == "uncited_evidence"]
    assert len(bad) == 1 and bad[0].parsed_value == pytest.approx(7.7)
    assert bad[0].asset == "NVDA" and "NVDA's tool results" in bad[0].note
    assert report.n_uncited_evidence == 1 and not report.passed
    # And with no traced figure in the section, the explanation is uncited too.
    assert report.n_unsupported_causal == 1

    # The tools' own figures pass: the 1.52 ratio is NVDA vol over SPY vol.
    assert check_with(
        {"NVDA": "The move looks market-wide: NVDA's volatility was 1.52x the benchmark's."},
        nvda_market_wide,
    ).passed
    # A fabricated peer figure in a portfolio sentence about NVDA.
    report = check_with("NVDA's correlation with its peers rose to 0.97.", nvda_market_wide)
    assert statuses(report) == ["uncited_evidence"]
    # With no investigation, an untraceable figure is plainly unverified.
    report = check_with({"MSFT": "MSFT's correlation with its peers is 0.97."})
    assert statuses(report) == ["unverified_number"]


def test_evidence_is_per_ticker(check_with, nvda_market_wide):
    # NVDA's tool figure attributed to MSFT is misattributed, not verified.
    report = check_with({"MSFT": "MSFT's 20-day volatility on 2020-03-16 was 119.3%."}, nvda_market_wide)
    assert statuses(report) == ["wrong_asset"]
    assert report.claims[0].matched_field.startswith("NVDA.evidence[")
    # Metrics no tool returns are checked on the snapshot only: 78.3% is SPY's
    # volatility, not NVDA's VaR.
    report = check_with({"NVDA": "NVDA's 95% VaR is 78.3%."}, nvda_market_wide)
    assert statuses(report) == ["unverified_number"]
    # Error results carry no figure.
    failed = investigation(
        "NVDA", "market_wide",
        [ToolCall("check_peer_correlation", {"ticker": "NVDA", "window": 20}, "",
                  {"error": "no_peer_group", "message": "no peer group configured"}, None,
                  "no_peer_group")],
    )  # fmt: skip
    assert evidence_facts({"NVDA": failed}) == {"NVDA": []}


def test_guardrail_allows_snapshot_relational(check_with):
    report = check_with("Diversification benefit fell as pairwise correlations rose.")
    assert report.passed, report.claims
    (c,) = causal(report)
    assert c.status == "verified" and c.note.startswith("relational")
    # A relational marker pointing at something outside the data fails.
    report = check_with({"NVDA": "NVDA's 20-day volatility eased as markets calmed."})
    (c,) = causal(report)
    assert c.status == "unsupported_causal" and '"markets calmed"' in c.note
    # Directions on each side are still check 3's.
    flipped = check_with("Diversification benefit widened as pairwise correlations eased.")
    assert flipped.n_wrong_direction == 2 and flipped.n_unsupported_causal == 0


def test_as_is_relational_only_as_a_conjunction(check_with):
    for sentence in (
        "As of 2020-03-20, portfolio 95% VaR is 1.87%.",
        "NVDA's 95% VaR is 3.1%, as high as any holding's.",
        "Risk measures such as VaR are computed daily.",
        "Portfolio VaR rose to 1.87%, as expected.",
    ):
        assert causal(check_with(sentence)) == [], sentence


def test_guardrail_portfolio_paragraph_can_pass(check_with, snapshot, bt):
    paragraph = (
        "Portfolio 95% VaR is 1.87%, in line with the 1.72% parametric estimate. "
        "As mean pairwise correlation rose to 0.52, the diversification benefit fell to 0.58%. "
        "Portfolio volatility rose to 22.6% alongside higher 20-day volatility in AAPL and MSFT. "
        "NVDA remains the largest contributor, reflecting its 95% VaR of 3.1% and 25% weight, "
        "consistent with its 27 breaches against 25.2 expected."
    )
    # Zero investigations, passed as an empty list (a run with no escalation) or not at all.
    for investigations in ([], None):
        report = verify_commentary(paragraph, snapshot, bt, investigations=investigations)
        assert report.passed, [c for c in report.claims if c.status != "verified"]
        assert report.n_verified == len(report.claims)
    relational = causal(report)
    assert len(relational) == 4 and all(c.status == "verified" for c in relational)
    # The regression this guards: the same paragraph with one explanatory
    # marker fails, but only that sentence.
    report = check_with(paragraph.replace("alongside", "driven by"))
    assert report.n_unsupported_causal == 1


# --------------------------------------------------------------------------
# Readings fixed after the first live writer draft (T6.1, 2020-03-20)
# --------------------------------------------------------------------------
# The draft's own sentences, with this fixture's figures. Each failed before
# although the draft was right (or, for "5%", quoted a figure DATA now has).


def test_bare_confidence_labels_in_var_sentences(check):
    # "Portfolio VaR at 95% stands at 3.28% and at 99% at 5.25%"
    report = check("Portfolio VaR at 95% stands at 1.87% and at 99% at 3.1%.")
    assert report.passed, report.claims
    assert sorted(c.parsed_value for c in report.claims) == pytest.approx([0.0187, 0.031])
    # "portfolio VaR 95% rose +0.85%": the label in either word order.
    report = check("Over the period, portfolio VaR 95% rose +0.09%.")
    assert report.passed and only(report).matched_field == "portfolio.change.portfolio_var_95"
    # Only 95/99 exactly, and only in a VaR sentence: other figures are still claims.
    assert not check("Portfolio VaR at 95% stands at 9.9%.").passed
    assert only(check("NVDA's weight is 95%.")).status == "unverified_number"


def test_bracketed_tickers_name_the_asset(check):
    # "ranging from 0.5346 (NVDA-XOM) to 0.7772 (AAPL-MSFT)"
    report = check("Pairwise correlations range from 0.47 (MSFT-NVDA) to 0.61 (AAPL-MSFT).")
    assert report.passed, report.claims
    assert [c.asset for c in report.claims if c.parsed_value] == ["MSFT", "AAPL"]
    # A pair whose first ticker doesn't have that correlation is misattributed.
    assert only(check("NVDA's highest correlation is 0.61 (NVDA-MSFT).")).status == "wrong_asset"


def test_expected_breach_rate_is_data(check):
    # "breach rates above the expected 5% level": 1 - 95% confidence.
    report = check("All holdings show breach rates above the expected 5% level.")
    assert report.passed and only(report).matched_field.endswith("backtest.expected_breach_rate")
    assert not check("All holdings show breach rates above the expected 7% level.").passed


def test_recent_breach_count_is_evidence(check_with, nvda_market_wide):
    # "breach clustering shows 10 breaches in the last 20 days" (breaches_last_20d).
    clustering = tool("check_breach_clustering", {"ticker": "NVDA"}, {
        "n_breaches": 39, "expected_breaches": 25.2, "n_days": 504, "max_consecutive": 3,
        "breaches_last_20d": 10, "p_value_ind": 0.0293, "clustered": True,
    })  # fmt: skip
    inv = dataclasses.replace(nvda_market_wide, evidence_chain=[*nvda_market_wide.evidence_chain, clustering])
    text = "The move looks market-wide: breach clustering shows {} breaches in the last 20 days."
    report = check_with({"NVDA": text.format(10)}, inv)
    assert report.passed, report.claims
    assert report.claims[0].matched_field == "NVDA.evidence[3].check_breach_clustering.breaches_last_20d"
    assert check_with({"NVDA": text.format(12)}, inv).n_uncited_evidence == 1


# --------------------------------------------------------------------------
# T7.1 finding (1): the 2020-03-16 timed run
# --------------------------------------------------------------------------

# NVDA's section, verbatim from runs/2020-03-16_20261206T081249Z.json.
NVDA_0316 = (
    "NVDA's 20-day volatility is 119.33% and has risen, with a change of +78.87%. "
    "VaR has understated losses: 39 breaches against 25.2 expected. "
    "The investigation concluded with high confidence that the move is market-wide, "
    "with the benchmark comparison putting SPY volatility at 78.30%. "
    "The peer correlation check found correlation with peers at 0.9206."
)


@pytest.fixture
def check_0316(snapshot, bt, nvda_market_wide):
    """The run's NVDA figures: a +78.87% vol change next to SPY's 78.30%, and
    a Kupiec p of 0.0088 that "0.9206" read as 0.9206% falls within."""
    nvda = dataclasses.replace(
        snapshot.per_asset["NVDA"],
        vol_20d=1.1933139706297882,
        change={"vol_20d": 0.7886655707730192},
    )
    snap = dataclasses.replace(snapshot, per_asset={**snapshot.per_asset, "NVDA": nvda})
    tests = {**bt, "NVDA": dataclasses.replace(bt["NVDA"], n_breaches=39, p_value_uc=0.008787081330032337)}
    chain = list(nvda_market_wide.evidence_chain)
    chain[1] = dataclasses.replace(
        chain[1], result_values={**chain[1].result_values, "corr_current": 0.9206187195596277}
    )
    inv = dataclasses.replace(nvda_market_wide, evidence_chain=chain)

    def run(text):
        return verify_commentary({"NVDA": text}, snap, tests, investigations=[inv])

    return run


def test_evidence_figure_near_a_snapshot_value_is_still_cited(check_0316):
    report = check_0316(NVDA_0316)
    assert report.passed, [c for c in report.claims if c.status != "verified"]
    matched = {round(c.parsed_value, 4): c.matched_field for c in report.claims if c.parsed_value is not None}
    assert matched[0.783] == "NVDA.evidence[0].compare_to_benchmark.benchmark_vol"
    assert matched[0.9206] == "NVDA.evidence[1].check_peer_correlation.corr_current"
    # The same section's snapshot figures stay snapshot figures.
    assert matched[0.7887] == "NVDA.change.vol_20d"
    assert matched[1.1933] == "NVDA.vol_20d"


@pytest.mark.parametrize(
    "figure_sentence",
    [
        # The snapshot's change is within 1% of SPY's volatility but isn't it.
        "The investigation found the move market-wide, with volatility up 78.87%.",
        # ticker_vol equals the snapshot's vol_20d, but this sentence doesn't
        # speak for the investigation.
        "NVDA's 20-day volatility is 119.33%. The move was market-wide.",
    ],
)
def test_snapshot_figures_do_not_count_as_citations(check_0316, figure_sentence):
    report = check_0316(figure_sentence)
    assert not report.passed
    assert [c.note for c in report.claims if c.status != "verified"] == [
        "cites no figure from NVDA's evidence chain"
    ]


# --------------------------------------------------------------------------
# T6.5: no false accepts from bare numbers
# --------------------------------------------------------------------------


@pytest.fixture
def check_small(snapshot, bt):
    """NVDA's Kupiec p-value is 0.0092, which "0.92" read as 0.92% matches."""
    tests = {**bt, "NVDA": dataclasses.replace(bt["NVDA"], p_value_uc=0.0092)}
    anomaly = AnomalyRecord(
        ticker="NVDA", observed_on=dt.date(2020, 3, 16), method="zscore", metric="return",
        value=-0.0512, score=4.1, severity="high", agreement="zscore_only",
    )  # fmt: skip

    def run(text):
        return verify_commentary({"NVDA": text}, snapshot, tests, [anomaly])

    return run


# Each figure is 100 times a plain-number field (or a field of another metric),
# and each sentence passed before T6.5.
WRONG_BARE_FIGURES = [
    "NVDA's Kupiec p-value is 0.92.",  # p_value_uc 0.0092
    "NVDA's peer correlation check found correlation with peers at 0.92.",  # the same, inherited
    "The correlation between AAPL and NVDA is 48.",  # correlation 0.48
    "NVDA's excess kurtosis is 680.",  # kurtosis 6.8
    "NVDA's anomaly score is 410.",  # z-score 4.1
]


@pytest.mark.parametrize("sentence", WRONG_BARE_FIGURES)
def test_bare_number_is_not_a_percentage_of_a_plain_field(check_small, sentence):
    assert statuses(check_small(sentence))[-1] != "verified"


@pytest.mark.parametrize(
    "sentence",
    [
        "NVDA's 95% VaR is 3.10.",  # a fraction: the percentage reading stands
        "NVDA's 95% VaR is 0.031.",
        "NVDA's 20-day volatility is 42.13.",
        "NVDA's Kupiec p-value is 0.0092.",  # a plain number, as written
        "NVDA's 27 breaches are independent (p 0.17).",  # "p 0.17" names the p-value
        "NVDA's most severe anomaly is a return of -5.12% on 2020-03-16, with a score of 4.10.",
    ],
)
def test_right_figures_still_pass(check_small, sentence):
    report = check_small(sentence)
    assert report.passed, report.claims


@pytest.mark.parametrize(
    "sentence",
    [
        # NVDA's 20-day volatility, its kurtosis, and its 95% VaR read as the 99%.
        "NVDA's 95% VaR is 3.10%, and it posted 42.13%.",
        "NVDA's breaches number 27, with a figure of 6.8 besides.",
        "Portfolio VaR at 95% stands at 1.87% and at 99% at 1.87%.",
    ],
)
def test_inherited_metric_does_not_widen(check_small, sentence):
    assert statuses(check_small(sentence))[-1] == "unverified_number"


def test_borrowed_volatility_takes_its_clauses_window(check):
    assert check({"NVDA": "Its 20-day volatility is 42.13% vs. 38.5% over 60 days."}).passed
    assert not check({"NVDA": "Its 20-day volatility is 42.13% vs. 38.5%."}).passed


def test_listed_figures_pair_with_listed_holdings(check):
    right = "AAPL, MSFT and NVDA show 24, 22 and 27 breaches."
    assert check(right).passed
    swapped = check("AAPL, MSFT and NVDA show 22, 24 and 27 breaches.")
    assert [(c.asset, c.status) for c in swapped.claims] == [
        ("AAPL", "wrong_asset"), ("MSFT", "wrong_asset"), ("NVDA", "verified"),
    ]  # fmt: skip


def test_bare_number_without_a_metric_is_read_as_written(check):
    """No metric named: "24" is not MSFT's 0.24 volatility."""
    assert not check({"MSFT": "MSFT shows 24."}).passed  # nor AAPL's 24 breaches, its own
    assert check({"MSFT": "MSFT shows 0.24."}).passed
    assert check({"MSFT": "MSFT shows 24%."}).passed


def test_noun_form_direction_names_its_own_metric(check):
    """'a sharp rise in correlation' is about correlation, not the metric earlier
    in the clause (eval run 20261226T205833Z, high_vol_2020_03: read as the
    diversification benefit rising, a false wrong_direction)."""
    rep = check({"portfolio_summary": "The thin 0.58% diversification benefit comes alongside a sharp rise in correlation."})
    assert rep.passed, [(c.status, c.matched_field) for c in rep.claims]
    # The ordinary reading still applies, and still catches a reversed direction.
    assert only(check({"portfolio_summary": "The diversification benefit rose."})).status == "wrong_direction"
    assert check({"portfolio_summary": "A sharp fall in correlation."}).claims[0].status == "wrong_direction"


def test_holding_pair_names_are_not_outside_names(check):
    """DATA's pairwise_correlation keys ('AAPL-NVDA') are not outside names
    (eval run 20261226T205833Z: three false unsupported_causal rejects)."""
    rep = check({"portfolio_summary": "Diversification is limited, with the AAPL-NVDA pair alongside a mean pairwise correlation of 0.52."})
    assert "unsupported_causal" not in statuses(rep), rep.claims
    bad = check({"portfolio_summary": "Diversification is limited, with the AAPL-ACME pair alongside a mean pairwise correlation of 0.52."})
    assert "unsupported_causal" in statuses(bad)


def test_large_recent_fall_is_a_verified_figure(snapshot, bt):
    """A fall the anomaly detectors didn't flag is still DATA the writer may quote."""
    text = {"NVDA": "NVDA fell 7.31% on 2020-03-18."}
    without = verify_commentary(text, snapshot, bt)
    assert "unverified_number" in statuses(without)
    with_fall = verify_commentary(text, snapshot, bt, recent_falls={"NVDA": ("2020-03-18", -0.0731)})
    assert with_fall.passed, with_fall.claims
