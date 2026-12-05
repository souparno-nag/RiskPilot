"""Typed data contracts passed between pipeline stages (Design §8).

Every arrow in the data-flow contract (§5) is one of these frozen dataclasses,
never a loose dict. No logic lives here beyond trivial derived properties.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, Optional

import pandas as pd

__all__ = [
    "MarketPanel",
    "AssetRisk",
    "PortfolioRisk",
    "RiskSnapshot",
    "BacktestResult",
    "AnomalyRecord",
    "Escalation",
    "ToolCall",
    "InvestigationResult",
    "CommentaryDraft",
    "ReviewVerdict",
    "Claim",
    "GuardrailReport",
]


@dataclass(frozen=True)
class MarketPanel:
    """Two-tier universe. Portfolio math uses portfolio_tickers only;
    diagnostic tools may read any column."""

    adj_close: pd.DataFrame  # [dates × universe]
    volume: pd.DataFrame  # [dates × universe] — needed by
    # check_volume_profile and volume_z
    portfolio_tickers: list[str]
    context_tickers: list[str]  # benchmark + sector ETFs + peers
    as_of: date  # no row is dated after this
    fetched_at: datetime
    last_data_date: date
    unavailable: dict[str, str]  # ticker → reason, for graceful degradation

    @property
    def universe(self) -> list[str]:
        return self.portfolio_tickers + self.context_tickers


@dataclass(frozen=True)
class AssetRisk:
    ticker: str
    var_95: float  # positive number = loss magnitude, as fraction
    var_99: float
    vol_20d: float  # annualized
    vol_60d: float
    latest_return: float
    n_observations: int
    excess_kurtosis: float  # used by the anomaly router
    change: dict[str, float]  # signed change vs direction_lag_days earlier,
    # keys: vol_20d, vol_60d, var_95, var_99.
    # Ground truth for direction claims (§10.5)


@dataclass(frozen=True)
class PortfolioRisk:
    weights: dict[str, float]
    portfolio_var_95: float  # PRIMARY — historical simulation
    portfolio_var_99: float
    portfolio_var_95_vcv: float  # SECONDARY — variance-covariance, comparison
    vcv_divergence: float  # var_95 - var_95_vcv; large ⇒ fat tails
    portfolio_vol: float  # annualized
    correlation_matrix: pd.DataFrame
    covariance_matrix: pd.DataFrame
    diversification_benefit: float  # sum(w_i * asset VaR_i) - portfolio VaR
    mean_pairwise_corr: float  # mean off-diagonal correlation
    change: dict[str, float]  # signed change vs direction_lag_days
    # earlier, keys: portfolio_var_95,
    # portfolio_vol, diversification_benefit,
    # mean_pairwise_corr


@dataclass(frozen=True)
class RiskSnapshot:
    as_of: date
    per_asset: dict[str, AssetRisk]
    portfolio: PortfolioRisk


@dataclass(frozen=True)
class BacktestResult:
    ticker: str
    confidence: float  # 0.95
    n_days: int
    n_breaches: int  # PRIMARY display figure
    expected_breaches: float  # PRIMARY display figure
    breach_rate: float
    lr_uc: float  # Kupiec unconditional coverage
    p_value_uc: float
    lr_ind: float  # Christoffersen independence
    p_value_ind: float
    independent: bool  # breaches not clustered
    status: Literal["calibrated", "miscalibrated", "inconclusive"]
    low_power_warning: bool  # True when n_breaches < 25
    note: Optional[str]
    breach_dates: list[date]  # the test days breached, in order;
    # check_breach_clustering reads these (§12.0)


@dataclass(frozen=True)
class AnomalyRecord:
    ticker: str
    observed_on: date
    method: Literal["zscore", "iforest"]
    metric: str  # "vol_20d" | "return" | "multivariate"
    value: float
    score: float  # z-value, or sklearn score_samples (the negated paper
    # anomaly score): lower = more anomalous (§11.3 path b)
    severity: Literal["low", "medium", "high"]
    agreement: Literal["both", "zscore_only", "iforest_only"]


@dataclass(frozen=True)
class Escalation:
    ticker: str
    source: Literal["anomaly_high", "iforest_extreme", "backtest_failure"]
    priority: Literal["high", "medium", "low"]
    trigger: dict  # the anomaly + backtest evidence that fired


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict
    result_summary: str  # short, LLM-readable
    result_values: dict  # {field: value} — what the guardrail checks against
    changed_hypothesis: Optional[bool]  # efficiency metric. Filled in at
    # conclusion (§12.0); None = the LLM never
    # saw this result (last call before the cap)
    error: Optional[str]


@dataclass(frozen=True)
class InvestigationResult:
    ticker: str
    hypothesis: Literal[
        "idiosyncratic", "market_wide", "regime_change", "data_artifact", "inconclusive"
    ]
    confidence: Literal["low", "medium", "high"]
    evidence_chain: list[ToolCall]
    reasoning: str
    n_iterations: int
    terminated_by: Literal["concluded", "iteration_cap", "error"]
    model: str


@dataclass(frozen=True)
class CommentaryDraft:
    portfolio_summary: str
    per_asset: dict[str, str]
    model: str
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class ReviewVerdict:
    verdict: Literal["commit", "disagree", "affirm"]
    reasoning: str
    revised_sections: Optional[dict[str, str]]  # only on "disagree". Keys
    # are "portfolio_summary" or a ticker
    # from draft.per_asset; sections not
    # listed keep the draft's text
    added_observation: Optional[str]  # only on "commit"
    inconclusive: bool  # validation failed twice
    model: str


@dataclass(frozen=True)
class Claim:
    sentence: str
    asset: Optional[str]  # resolved ticker, None if unattributable
    metric: Optional[str]  # "vol_20d" | "var_95" | ...
    parsed_value: Optional[float]
    stated_direction: Optional[Literal["up", "down"]]
    matched_field: Optional[str]
    status: Literal[
        "verified",
        "unverified_number",
        "wrong_asset",
        "wrong_direction",
        "unsupported_causal",
        "uncited_evidence",
    ]
    note: Optional[str] = None  # why, in words: what the writer has to fix
    # (checks 4-5 always set it; the self-correction cycle sends it back)


@dataclass(frozen=True)
class GuardrailReport:
    claims: list[Claim]
    n_verified: int
    n_unverified_number: int
    n_wrong_asset: int
    n_wrong_direction: int
    n_unsupported_causal: int
    n_uncited_evidence: int
    passed: bool  # all five failure counts == 0
