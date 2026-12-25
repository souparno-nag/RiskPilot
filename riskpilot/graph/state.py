"""Graph state schemas (Design §9).

`RiskPilotState` is the main graph's state; `InvestigationState` is the
investigator subgraph's, one instance per escalated ticker (§9.1).

Keys annotated with ``operator.add`` are accumulators: LangGraph merges every
write to them by list concatenation instead of overwriting. That is what lets
the parallel ``zscore``/``iforest`` branches both append to ``anomalies``,
and what collects the N concurrent ``Send`` results into ``investigations``.
Without the reducer one branch silently overwrites the other, or LangGraph
raises ``InvalidUpdateError`` when two branches write in the same step.

Every key a node writes must be declared here: LangGraph drops updates to
keys that aren't in the schema.
"""

import operator
from datetime import date
from typing import Annotated, Literal, Optional, TypedDict

import pandas as pd

from riskpilot.models import (
    AnomalyRecord,
    BacktestResult,
    CommentaryDraft,
    Escalation,
    GuardrailReport,
    InvestigationResult,
    MarketPanel,
    ReviewVerdict,
    RiskSnapshot,
    ToolCall,
)

__all__ = ["RiskPilotState", "InvestigationState"]


class RiskPilotState(TypedDict, total=False):
    # inputs
    tickers: list[str]
    weights: dict[str, float]
    lookback_days: int
    as_of: date  # today for live runs; a past date for eval cases. All
    # date-relative rules measure from here, never the clock.

    # data stage
    panel: Optional[MarketPanel]  # adj_close + volume, full universe
    returns: Optional[pd.DataFrame]  # log returns, FULL universe
    data_quality: Optional[dict]  # {"stale": bool, "missing": [...],
    # "frozen": [...], "n_rows": int}; see nodes.assess_data_quality
    refetch_count: int  # guards against an infinite retry loop

    # compute stage
    snapshot: Optional[RiskSnapshot]
    backtest: Optional[dict[str, BacktestResult]]

    # routing
    anomaly_method: Optional[str]  # "zscore" | "both"
    escalations: list[Escalation]  # written by the select_escalations node
    escalated_tickers: list[str]  # same, tickers only (writer prompt)

    # detection: accumulator, both branches may append (raw detector output)
    anomalies: Annotated[list[AnomalyRecord], operator.add]
    merged_anomalies: Optional[list[AnomalyRecord]]  # merge_anomalies node:
    # agreement-labelled and ranked, written once. The reducer above can't be
    # overwritten, so every later reader uses this key.
    iforest_scores: Optional[dict[str, pd.Series]]  # ticker → raw
    # score_samples for every scored day in the window; written by the
    # iforest node only. §11.3 path (b) ranks against it.

    # investigation: one result per escalated ticker, merged from the fan-out
    investigations: Annotated[list[InvestigationResult], operator.add]

    # LLM stage
    draft: Optional[CommentaryDraft]
    review: Optional[ReviewVerdict]
    final_commentary: Optional[dict[str, str]]  # what renders: the draft with
    # the reviewer's revisions or added observation (reviewer.final_sections)
    guardrail: Optional[GuardrailReport]  # checks final_commentary
    correction_attempts: int  # self-correction rounds run (T6.4); the
    # cap is max_corrections in config (2)
    correction_failures: tuple[str, ...]  # the failed claims the last round
    # was sent; the same ones again end the cycle
    correction_failed: Optional[str]  # a correction round's writer call
    # failed: the run ends on the last checked text, flagged

    # whole-run budget (investigator.whole_run_budget_seconds, §17.1)
    run_deadline: Optional[float]  # clock() reading past which no LLM stage
    # starts; None = no budget (tests, eval scripts)
    budget_exhausted: Optional[str]  # set by the LLM stage that found the
    # budget spent: the run ends; unchecked text never renders

    # diagnostics
    errors: Annotated[list[str], operator.add]


class InvestigationState(TypedDict, total=False):
    # scope: set once by Send()
    ticker: str
    trigger: dict  # the anomaly + backtest evidence that escalated it
    priority: Literal["high", "medium", "low"]
    snapshot: RiskSnapshot  # read-only context (portfolio tickers)
    returns: pd.DataFrame  # read-only, FULL universe
    panel: MarketPanel  # read-only, adj_close AND volume: check_volume_profile,
    # decompose_drawdown and check_data_integrity need prices and volume
    backtest: dict[str, BacktestResult]  # check_breach_clustering needs this
    peers: list[str]  # resolved from peer_map at dispatch
    benchmark: str

    # loop state
    evidence: Annotated[list[ToolCall], operator.add]
    iteration: int
    called_signatures: Annotated[list[str], operator.add]  # no-repeat guard
    pending_tool: Optional[str]  # set by investigator_node, consumed by
    pending_args: Optional[dict]  # tool_node. None = no tool this turn: the
    # router goes to conclude. Must be declared: LangGraph only keeps
    # updates to keys in the schema

    # working hypothesis, updated each turn (the efficiency metric's source)
    working_hypothesis: Optional[str]
    working_confidence: Optional[str]
    hypothesis_trace: Annotated[list[tuple[str, str]], operator.add]
    # (hypothesis, confidence) after each LLM turn; source of changed_hypothesis
    reasoning: Optional[str]  # the latest LLM turn's reasoning
    model: Optional[str]  # the model the LLM reported for its latest turn
    error: Optional[str]  # why the LLM half failed (no response, unusable
    # JSON, timeout); conclude_node then sets terminated_by="error"
    deadline: Optional[float]  # clock() reading past which no LLM call
    # starts; set by the investigate wrapper (investigator.timeout_seconds)
    timed_out: Optional[bool]  # the error is the timeout: the result keeps
    # the latest working hypothesis, as on the iteration cap
    run_deadline: Optional[float]  # the main run's deadline (Send payload);
    # the wrapper folds it into ``deadline``
    deadline_reason: Optional[str]  # the timeout message when the run's
    # budget, not timeout_seconds, set the deadline

    # terminal
    result: Optional[InvestigationResult]
