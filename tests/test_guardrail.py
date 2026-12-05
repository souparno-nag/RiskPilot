"""T4.3: guardrail checks 1–3 (Design §10.5). Hand-written commentary, no LLM."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from riskpilot.core.guardrail import ground_truth, verify_commentary
from riskpilot.models import AnomalyRecord, AssetRisk, BacktestResult, PortfolioRisk, RiskSnapshot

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
    assert [(c.metric, c.stated_direction) for c in ok.claims] == [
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
    assert report.n_unsupported_causal == report.n_uncited_evidence == 0  # checks 4-5 are T6.2


def test_ground_truth_skips_non_finite(snapshot):
    snap = RiskSnapshot(
        as_of=snapshot.as_of,
        per_asset={
            "NVDA": AssetRisk(**{**snapshot.per_asset["NVDA"].__dict__, "var_99": float("nan")})
        },
        portfolio=snapshot.portfolio,
    )
    assert "NVDA.var_99" not in {f.path for f in ground_truth(snap)}
