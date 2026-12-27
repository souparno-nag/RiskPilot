# RiskPilot — Design Document (HLD + LLD)

**Version:** 1.0
**Status:** Design / pre-implementation
**Companion doc:** `RiskPilot_Requirements.md` v2.0
**Last updated:** 2026-08-13

---

# Part I — High-Level Design (HLD)

## 1. Design philosophy

Three principles drive every decision below:

1. **Every computation is deterministic; an LLM decides which computations to
   run.** All risk math (VaR, volatility, covariance, Kupiec, Christoffersen)
   and all eight diagnostic tools are pure, testable Python. No LLM ever
   produces a number. The Investigator (§12.4) selects *which* tools to call
   and forms a hypothesis from their results; every figure it cites traces to a
   logged tool return. This is a deliberate amendment to the original
   "deterministic core, probabilistic edge" framing — LLM judgment now enters
   the analytical path, but only as a *selector*, never as a calculator.
2. **State flows, functions are pure.** Every LangGraph node is a function of
   the form `(state) -> partial_state`. Nodes never mutate global state, never
   call each other directly, and never hold hidden internal state. This makes
   every node independently unit-testable without spinning up the graph.
3. **Nothing reaches the user unverified.** LLM output passes a reviewer and a
   numeric guardrail before it renders. Failure of either is *displayed*, not
   silently swallowed.

## 2. Layered architecture

```
┌─────────────────────────────────────────────────────────┐
│  Presentation layer          streamlit_app/              │
│  Renders state. Contains zero business logic.            │
└───────────────────────────┬─────────────────────────────┘
                            │ reads RiskPilotState
┌───────────────────────────▼─────────────────────────────┐
│  Orchestration layer         graph/                      │
│  LangGraph: node wiring, conditional edges, state schema │
└───────────────────────────┬─────────────────────────────┘
                            │ calls
┌───────────────────────────▼─────────────────────────────┐
│  Domain layer                core/                       │
│  Pure functions: risk math, backtest, anomaly detection  │
│  No LangGraph imports. No I/O. Fully unit-testable.      │
└───────────────────────────┬─────────────────────────────┘
                            │ calls
┌───────────────────────────▼─────────────────────────────┐
│  Adapter layer               adapters/                   │
│  yfinance client, LLM client, cache, config              │
│  Only layer that touches network or disk.                │
└─────────────────────────────────────────────────────────┘
```

**The key rule:** dependencies point downward only. `core/` must never import
from `graph/` or `adapters/`. This is what lets you test the entire risk engine
with a fabricated DataFrame and no network access.

## 3. Component responsibilities

| Component | Responsibility | Layer | Deterministic? |
|---|---|---|---|
| Data Retrieval | Fetch OHLCV, cache, clean | Adapter + graph node | Yes (given cache) |
| Risk Calculator | VaR, volatility, covariance, portfolio VaR | Domain | Yes |
| VaR Backtester | Breach count, Kupiec PoF test | Domain | Yes |
| Decision Router | Choose anomaly path, escalate assets | Orchestration | Yes (rule-based) |
| Z-score Detector | Univariate outlier flags | Domain | Yes |
| Isolation Forest Detector | Multivariate outlier flags | Domain | Yes (seeded) |
| **Diagnostic Tools (×8)** | Answer one specific question each | Domain | **Yes** |
| **Risk Investigator** | Select tools, accumulate evidence, form hypothesis | Orchestration (LLM) | **No** |
| Commentary Writer | Draft narrative from snapshot + investigation | Adapter (LLM) | No |
| Reviewer (DoC) | Disagree / commit / affirm on draft | Adapter (LLM) | No |
| Guardrail | Verify claims + evidence-chain citations | Domain | Yes |
| Dashboard | Render state | Presentation | Yes |
| Eval Harness | LLM-as-Judge + investigator metrics, offline | Standalone | No |

**The Investigator is the only component where an LLM enters the analytical
path.** It is nondeterministic in *what it chooses to compute*; everything it
computes is deterministic. Keeping that line clean is what makes the evidence
chain verifiable.

## 4. Graph topology

```
                            START
                              │
                    ┌─────────▼──────────┐
                    │  fetch_data         │
                    └─────────┬──────────┘
                              │
                     ┌────────▼─────────┐
                     │ conditional edge │  data_quality_router
                     └───┬──────────┬───┘
              stale/empty│          │ok
                    ┌────▼────┐     │
                    │ refetch │     │      (max 1 retry, then
                    │ (bypass │     │       proceed — or abort
                    │  cache) │     │       if a holding is missing)
                    └────┬────┘     │
                         └─────┬────┘
                     ┌─────────▼──────────┐
                     │  compute_risk       │
                     └─────────┬──────────┘
                               │
                     ┌─────────▼──────────┐
                     │  backtest_var       │
                     └─────────┬──────────┘
                               │
                      ┌────────▼─────────┐
                      │ conditional edge │  anomaly_method_router
                      └──┬────────────┬──┘
                  zscore │            │ both → zscore + iforest
                         │      ┌─────┴─────┐      (parallel)
                    ┌────▼──────▼─┐    ┌────▼──────┐
                    │   zscore    │    │  iforest  │
                    └──────┬──────┘    └─────┬─────┘
                           └───────────┬─────┘
                     ┌─────────────────▼──┐
                     │  merge_anomalies    │
                     │  (agreement logic)  │
                     └─────────┬──────────┘
                               │
                     ┌─────────▼──────────┐
                     │ select_escalations  │  rank, cap at 3, write
                     │                     │  escalations to state
                     └─────────┬──────────┘
                               │
                      ┌────────▼─────────┐
                      │ conditional edge │  escalation_router
                      └───┬──────────┬───┘
              escalated   │          │  none
                          │          │
        ╔═════════════════▼══════╗   │
        ║ INVESTIGATOR SUBGRAPH   ║   │   ← Send() fan-out,
        ║ one per escalated       ║   │     N determined at runtime
        ║ ticker (max 3)          ║   │
        ║                         ║   │
        ║   ┌──────────────────┐  ║   │
        ║   │ investigator_node│◄─╫───╫────────┐
        ║   │  LLM: reason over│  ║   │        │
        ║   │  evidence, emit  │  ║   │        │
        ║   │  tool_call | done│  ║   │        │
        ║   └───┬──────────┬───┘  ║   │        │
        ║       │          │ done ║   │        │
        ║  ┌────▼─────┐    │      ║   │        │
        ║  │ tool_node│────╫──────╫───╫────────┘
        ║  │ execute, │    │      ║   │  evidence appended
        ║  │ append   │    │      ║   │  (reducer merge)
        ║  └──────────┘    │      ║   │
        ║                  ▼      ║   │  bounds: max_iterations=6,
        ║       InvestigationResult   │  recursion_limit, no-repeat rule
        ╚══════════════════╪══════╝   │
                           └─────┬─────┘
                     ┌───────────▼────────┐
                     │  write_commentary   │  ← LLM
                     └─────────┬──────────┘
                               │        ◄──────────────────┐
                     ┌─────────▼──────────┐                │
                     │  review_commentary  │  ← LLM (DoC)   │
                     └─────────┬──────────┘                │
                               │                            │
                     ┌─────────▼──────────┐                │
                     │  guardrail_check    │                │
                     │  (deterministic)    │                │
                     └────┬───────────┬───┘                │
                   passed │           │ failed & retries<2  │
                          │           └────────────────────┘
                          │        SELF-CORRECTION CYCLE
                          ▼
                         END
```

**What makes LangGraph load-bearing here** — three things a DAG cannot do:

1. **Cycles.** `investigator_node ⇄ tool_node` is an edge back to a visited
   node. Neither the iteration count nor the tool sequence is known before
   running, so a fixed `for` loop is not equivalent.
2. **Runtime fan-out.** The `Send` API dispatches one subgraph per escalated
   ticker; N isn't known until the backtest completes. The graph's shape is
   determined at execution time.
3. **State accumulation via reducers.** Each investigator turn sees the full
   evidence log built by prior turns, merged by an `operator.add` reducer
   rather than overwritten.

Separately, two **deterministic** conditional routers (`data_quality_router`,
`anomaly_method_router`) handle rule-based branching. These are not agentic and
§11 says so explicitly — keeping the two categories distinct is the point.

**Wiring (`graph/build.py`, T3.3).** `build_graph(cfg, *, fetch)` binds
`cfg` into every router and node with `functools.partial`. `fetch` is the
market-data call (`fetch_panel`'s shape): the dashboard passes its
Streamlit-cached fetch, and tests pass a fake. `initial_state(cfg, as_of)`
derives the §9 inputs from `cfg`, and nodes read holdings, weights and
lookback from `cfg` too, so the two can't disagree. `fetch_data` writes the
resolved `as_of` back to state. After `backtest_var`, the anomaly edge
returns the node list to run (`["zscore"]` or `["zscore", "iforest"]`). Each
detector has its own edge into `merge_anomalies`, not a join, because a join
would wait forever for a forest that never runs on `"zscore"`. On `"both"`
the two run in the same step, so the merge runs once. The merge node writes
`merged_anomalies` and `anomaly_method` (`"both"` exactly when the forest
ran). `python -m riskpilot.graph.build [--as-of DATE]` runs it headless and
prints the result. The investigation stage is wired only when `build_graph`
gets an `llm` (§12.0 "Wiring (T5.2)").

## 5. Data flow contract

```
config.yaml ──► MarketPanel                [two-tier universe]
                  ├─ adj_close : DataFrame  [dates × universe]
                  ├─ volume    : DataFrame  [dates × universe]
                  ├─ portfolio_tickers : list[str]   (user holdings)
                  └─ context_tickers   : list[str]   (benchmark + peers)
                     │
                     ├──► DataFrame(returns) [log returns, FULL universe —
                     │                        tools need peer/benchmark series]
                     │
                     └──► RiskSnapshot {          [PORTFOLIO tickers only]
                              per_asset: {ticker: AssetRisk}
                              portfolio: PortfolioRisk
                          }
                              │
                              ├──► BacktestResult {ticker: KupiecResult}
                              │
                              └──► List[AnomalyRecord]
                                       │
                                       ├──► escalated_tickers
                                       │        │
                                       │        └──► List[InvestigationResult]
                                       │             (one per escalated ticker,
                                       │              each with evidence_chain)
                                       │
                                       └──► CommentaryDraft
                                                │
                                                └──► ReviewVerdict
                                                         │
                                                         └──► GuardrailReport
```

Every arrow is a typed object, not a loose dict. Types are defined in
`riskpilot/models.py` (§8 below).

## 6. Key design decisions and trade-offs

| Decision | Chosen | Rejected alternative | Why |
|---|---|---|---|
| Return type | Log returns | Simple returns | Time-additive; standard for volatility scaling by √252 |
| Single-asset VaR | Historical (empirical percentile) | Parametric normal | Markets have fat tails; empirical makes no distributional assumption |
| Portfolio VaR | **Historical simulation** (weights applied to historical returns, empirical percentile) | Variance-covariance as primary | Consistency with single-asset historical VaR; var-cov assumes joint normality, the exact assumption historical VaR exists to avoid. Var-cov retained as a **secondary comparison figure** — divergence between the two is itself informative |
| Backtest | Rolling out-of-sample VaR vs. realized | In-sample VaR | In-sample backtesting is circular and always "passes" |
| Calibration test | Kupiec PoF **+ Christoffersen independence** | Kupiec alone | Kupiec only tests breach *count*; Christoffersen tests whether breaches *cluster*. A model that fails in bursts passes Kupiec |
| Calibration output | Three-state: calibrated / miscalibrated / **inconclusive** | Binary pass-fail | Kupiec has weak power at n≈500; a binary badge implies confidence the statistic doesn't support |
| Anomaly routing | Rule-based router node | LLM-decided routing | Deterministic, cheap, explainable. Choosing *not* to use an LLM where a 5-line heuristic works is the engineering judgment |
| Reviewer verdicts | **Three**: disagree / commit / affirm | Two (DoC as published) | Forcing disagree-or-commit manufactures dissent or padding when the draft is simply fine — performative sycophancy inverted |
| Guardrail | **Fully deterministic**, structured claim checks | Second LLM call | An LLM checking an LLM shares failure modes and would be Reviewer #2, not a guardrail |
| Guardrail scope | (asset, metric, value, direction) + causal detection | Numeric matching only | Number-matching passes misattribution, reversed direction, and invented causes — the likeliest failure modes |
| State passing | Single typed `RiskPilotState` TypedDict | Per-node ad-hoc dicts | LangGraph merges partial state; typing catches key typos at dev time |

---

# Part II — Low-Level Design (LLD)

## 7. Repository structure

```
riskpilot/
├── config/
│   ├── portfolio.yaml          # tickers, weights, lookback
│   └── thresholds.yaml         # z-threshold, contamination, alpha
├── riskpilot/
│   ├── __init__.py
│   ├── models.py               # all dataclasses / TypedDicts
│   ├── adapters/
│   │   ├── market_data.py      # yfinance + parquet cache
│   │   ├── llm.py              # LLM client: OpenRouter, Groq, claude CLI
│   │   ├── run_store.py        # stored runs for the hosted demo (§13)
│   │   └── config_loader.py
│   ├── core/
│   │   ├── returns.py          # price → log returns
│   │   ├── risk.py             # VaR, volatility, covariance
│   │   ├── backtest.py         # breach counting, Kupiec
│   │   ├── anomaly.py          # z-score + isolation forest
│   │   ├── escalation.py       # §11.3 eligibility, priority, ranking
│   │   ├── diagnostics.py      # the 8 investigator tools (pure fns)
│   │   └── guardrail.py        # claim + evidence-chain verification
│   ├── agents/
│   │   ├── investigator.py     # ReAct loop node + tool dispatch
│   │   ├── commentary.py       # writer prompt + call
│   │   └── reviewer.py         # DoC prompt + call
│   ├── graph/
│   │   ├── state.py            # RiskPilotState + InvestigationState
│   │   ├── nodes.py            # node functions
│   │   ├── routers.py          # conditional edge functions
│   │   ├── subgraph.py         # investigator subgraph + Send fan-out
│   │   ├── build.py            # graph assembly
│   │   └── stream.py           # background run, events for the dashboard (§17.1)
│   └── prompts/
│       ├── investigator.txt
│       ├── commentary.txt
│       ├── reviewer.txt
│       └── judge.txt
├── app/
│   └── dashboard.py            # Streamlit
├── eval/
│   ├── cases.yaml              # stratified test cases
│   ├── contamination_sensitivity.py  # §10.4 check → README table (T2.5)
│   ├── README.md               # case selection methodology
│   ├── run_eval.py             # LLM-as-Judge harness
│   ├── timed_run.py            # per-stage timing of whole runs (§17.1)
│   ├── reviewer_log.jsonl      # verdict base-rate instrumentation
│   └── investigator_log.jsonl  # tool calls, hypotheses, iterations
├── tests/
│   ├── test_risk.py
│   ├── test_backtest.py
│   ├── test_anomaly.py
│   ├── test_diagnostics.py     # each tool, independently
│   ├── test_investigator.py    # loop bounds, no-repeat, termination
│   └── test_guardrail.py
├── data/cache/                 # gitignored parquet cache
├── runs/                       # stored runs (committed: the hosted demo reads them)
├── .env.example                # LLM provider, model and key settings (§12.1)
├── .python-version             # 3.12 (venv: python3.12 -m venv .venv)
├── pytest.ini                  # pythonpath = . so tests import riskpilot
├── requirements.txt
└── README.md
```

## 8. Data models (`riskpilot/models.py`)

```python
from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Optional
import pandas as pd

@dataclass(frozen=True)
class MarketPanel:
    """Two-tier universe. Portfolio math uses portfolio_tickers only;
    diagnostic tools may read any column."""
    adj_close: pd.DataFrame        # [dates × universe]
    volume: pd.DataFrame           # [dates × universe] — needed by
                                   # check_volume_profile and volume_z
    portfolio_tickers: list[str]
    context_tickers: list[str]     # benchmark + sector ETFs + peers
    as_of: date                    # no row is dated after this
    fetched_at: datetime
    last_data_date: date
    unavailable: dict[str, str]    # ticker → reason, for graceful degradation

    @property
    def universe(self) -> list[str]:
        return self.portfolio_tickers + self.context_tickers

@dataclass(frozen=True)
class AssetRisk:
    ticker: str
    var_95: float              # positive number = loss magnitude, as fraction
    var_99: float
    vol_20d: float             # annualized
    vol_60d: float
    latest_return: float
    n_observations: int
    excess_kurtosis: float     # used by the anomaly router
    change: dict[str, float]   # signed change vs direction_lag_days earlier,
                               # keys: vol_20d, vol_60d, var_95, var_99.
                               # Ground truth for direction claims (§10.5)

@dataclass(frozen=True)
class PortfolioRisk:
    weights: dict[str, float]
    portfolio_var_95: float        # PRIMARY — historical simulation
    portfolio_var_99: float
    portfolio_var_95_vcv: float    # SECONDARY — variance-covariance, comparison
    vcv_divergence: float          # var_95 - var_95_vcv; large ⇒ fat tails
    portfolio_vol: float           # annualized
    correlation_matrix: pd.DataFrame
    covariance_matrix: pd.DataFrame
    diversification_benefit: float # sum(w_i * asset VaR_i) - portfolio VaR
    mean_pairwise_corr: float      # mean off-diagonal correlation
    change: dict[str, float]       # signed change vs direction_lag_days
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
    confidence: float          # 0.95
    n_days: int
    n_breaches: int            # PRIMARY display figure
    expected_breaches: float   # PRIMARY display figure
    breach_rate: float
    lr_uc: float               # Kupiec unconditional coverage
    p_value_uc: float
    lr_ind: float              # Christoffersen independence
    p_value_ind: float
    independent: bool          # breaches not clustered
    status: Literal["calibrated", "miscalibrated", "inconclusive"]
    low_power_warning: bool    # True when n_breaches < 25
    note: Optional[str]
    breach_dates: list[date]   # the test days breached, in order. Read by
                               # check_breach_clustering (§12.0), which
                               # otherwise has no way to place the breaches

@dataclass(frozen=True)
class AnomalyRecord:
    ticker: str
    observed_on: date
    method: Literal["zscore", "iforest"]
    metric: str                # "vol_20d" | "return" | "multivariate"
    value: float
    score: float               # z-value, or sklearn score_samples (the
                               # negated paper anomaly score): LOWER = more
                               # anomalous, as §11.3 path (b) assumes
    severity: Literal["low", "medium", "high"]
    agreement: Literal["both", "zscore_only", "iforest_only"]

@dataclass(frozen=True)
class Escalation:
    ticker: str
    source: Literal["anomaly_high", "iforest_extreme", "backtest_failure"]
    priority: Literal["high", "medium", "low"]
    trigger: dict              # the anomaly + backtest evidence that fired

@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict
    result_summary: str        # short, LLM-readable
    result_values: dict        # {field: value} — what the guardrail checks against
    changed_hypothesis: Optional[bool]  # efficiency metric. Filled in at
                               # conclusion (§12.0); None = the LLM never
                               # saw this result (last call before the cap)
    error: Optional[str]

@dataclass(frozen=True)
class InvestigationResult:
    ticker: str
    hypothesis: Literal["idiosyncratic", "market_wide", "regime_change",
                        "data_artifact", "inconclusive"]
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
    inconclusive: bool                # validation failed twice
    model: str

@dataclass(frozen=True)
class Claim:
    sentence: str
    asset: Optional[str]       # resolved ticker, None if unattributable
    metric: Optional[str]      # "vol_20d" | "var_95" | ...
    parsed_value: Optional[float]
    stated_direction: Optional[Literal["up", "down"]]
    matched_field: Optional[str]
    status: Literal["verified", "unverified_number", "wrong_asset",
                    "wrong_direction", "unsupported_causal",
                    "uncited_evidence"]
    note: Optional[str] = None # why, in words: what the writer has to fix.
                               # Checks 4-5 always set it; the
                               # self-correction cycle sends it back

@dataclass(frozen=True)
class GuardrailReport:
    claims: list[Claim]
    n_verified: int
    n_unverified_number: int
    n_wrong_asset: int
    n_wrong_direction: int
    n_unsupported_causal: int
    n_uncited_evidence: int
    passed: bool               # all five failure counts == 0
```

## 9. Graph state (`riskpilot/graph/state.py`)

```python
from typing import TypedDict, Optional, Annotated
import operator

class RiskPilotState(TypedDict, total=False):
    # inputs
    tickers: list[str]
    weights: dict[str, float]
    lookback_days: int
    as_of: date                       # today for live runs; a past date for
                                      # eval cases. All date-relative rules
                                      # measure from here, never the clock.

    # data stage
    panel: Optional[MarketPanel]      # adj_close + volume, full universe
    returns: Optional[pd.DataFrame]   # log returns, FULL universe
    data_quality: Optional[dict]      # {"stale": bool, "missing": [...],
                                      #  "frozen": [...], "n_rows": int}
    refetch_count: int                # guards against infinite retry loop

    # compute stage
    snapshot: Optional[RiskSnapshot]
    backtest: Optional[dict[str, BacktestResult]]

    # routing
    anomaly_method: Optional[str]     # "zscore" | "both"
    escalations: list[Escalation]     # written by select_escalations node
    escalated_tickers: list[str]      # same, tickers only (writer prompt)

    # detection — accumulator, both branches may append (raw detector output)
    anomalies: Annotated[list[AnomalyRecord], operator.add]
    merged_anomalies: Optional[list[AnomalyRecord]]  # written once by the
                                      # merge_anomalies node: agreement-labelled
                                      # and ranked. The reducer above can't be
                                      # overwritten, so every later reader
                                      # (escalation, writer, dashboard) uses this
    iforest_scores: Optional[dict[str, pd.Series]]  # ticker → raw
                                      # score_samples for every scored day in
                                      # the window; written by the iforest
                                      # node only. §11.3 path (b) ranks
                                      # against it (T2.5)

    # investigation — one result per escalated ticker, merged from fan-out
    investigations: Annotated[list[InvestigationResult], operator.add]

    # LLM stage
    draft: Optional[CommentaryDraft]
    review: Optional[ReviewVerdict]
    final_commentary: Optional[dict[str, str]]  # what renders: the draft
                                      # with the reviewer's revisions or
                                      # added observation (§12.3, T6.3)
    guardrail: Optional[GuardrailReport]  # checks final_commentary
    correction_attempts: int          # self-correction rounds run; the cap
                                      # is max_corrections in config (2)
    correction_failures: tuple[str, ...]  # what the last round was sent;
                                      # the same again ends the cycle
    correction_failed: Optional[str]  # a correction round's writer call
                                      # failed: the run ends on the last
                                      # checked text, flagged (T6.4)

    # whole-run budget (T7.1, §17.1)
    run_deadline: Optional[float]     # clock() reading past which no LLM
                                      # stage starts; None = no budget
    budget_exhausted: Optional[str]   # set by the LLM stage that found the
                                      # budget spent; the run ends

    # diagnostics
    errors: Annotated[list[str], operator.add]
```

Note the `Annotated[..., operator.add]` on `anomalies`, `investigations`, and
`errors` — this is how LangGraph merges partial state when parallel branches
write. Without it, one branch silently overwrites the other. For
`investigations` it is what collects results from N concurrent `Send`
dispatches back into one list.

### 9.1 Investigation subgraph state (`InvestigationState`)

The subgraph has its own scoped state — a separate instance per escalated
ticker, so parallel investigations can't contaminate each other:

```python
class InvestigationState(TypedDict, total=False):
    # scope — set once by Send()
    ticker: str
    trigger: dict                     # the anomaly + backtest that escalated it
    priority: Literal["high", "medium", "low"]
    snapshot: RiskSnapshot            # read-only context (portfolio tickers)
    returns: pd.DataFrame             # read-only, FULL universe
    panel: MarketPanel                # read-only — adj_close AND volume.
                                      # Required: check_volume_profile,
                                      # decompose_drawdown, and
                                      # check_data_integrity all need prices
                                      # and volume, not returns.
    backtest: dict[str, BacktestResult]  # check_breach_clustering needs this
    peers: list[str]                  # resolved from peer_map at dispatch
    benchmark: str

    # loop state
    evidence: Annotated[list[ToolCall], operator.add]
    iteration: int
    called_signatures: Annotated[list[str], operator.add]  # no-repeat guard
    pending_tool: Optional[str]       # set by investigator_node,
    pending_args: Optional[dict]      # consumed by tool_node. Must be
                                      # declared: LangGraph only keeps
                                      # updates to keys in the schema

    # working hypothesis, updated each turn — enables the efficiency metric
    working_hypothesis: Optional[str]
    working_confidence: Optional[str]
    hypothesis_trace: Annotated[list[tuple[str, str]], operator.add]
                                      # (hypothesis, confidence) after each
                                      # LLM turn; source of changed_hypothesis
    reasoning: Optional[str]          # the latest LLM turn's reasoning
    model: Optional[str]              # the model the LLM reported, latest turn
    error: Optional[str]              # why the LLM half failed (no response,
                                      # unusable reply, timeout)
                                      # → terminated_by="error"
    deadline: Optional[float]         # clock() reading past which no LLM
                                      # call starts; set by the investigate
                                      # wrapper from timeout_seconds
    timed_out: Optional[bool]         # the error is the timeout: the result
                                      # keeps the working hypothesis

    # terminal
    result: Optional[InvestigationResult]
```

`called_signatures` holds `f"{tool}:{sorted(args.items())}"` strings, one per
call actually run. Before dispatch, the tool node checks whether a signature
has already appeared `repeat_call_limit` (2) times; if so it returns a note
saying the call was already made rather than re-running it.
Repeating an identical call is the clearest symptom of a stuck loop, and
answering it with the same result is what keeps it stuck.

## 10. Core algorithms

### 10.0 Market data (`adapters/market_data.py`)

`fetch_panel(cfg, *, as_of=None, refresh=False, cache_dir, downloader, clock)
-> MarketPanel`. `as_of` falls back to `cfg.portfolio.as_of`, then today.
`refresh=True` bypasses the cache (the router's single refetch, §11.1).
`downloader(tickers, start, end) -> {ticker: frame[adj_close, volume]}` and
`clock` are injectable so tests never touch the network.

- **Universe:** `cfg.universe` (holdings, then the resolved context tier, §16).
- **Window:** `lookback_days + backtest_window + 1` price rows ending at
  `as_of` (504 + 250 + 1 = 755). The extra row is consumed by the first log
  return, so returns hold exactly `backtest_window` warm-up days plus
  `lookback_days` test days, which `test_backtest_test_period_spans_lookback`
  relies on.
- **Point in time:** no row is dated after `as_of`.
- **Completed sessions only:** a bar is final once the US regular session
  closes (16:00 America/New_York; early closes are treated as 16:00, and
  holidays aren't modelled). `last_complete_session(now)` is the latest
  weekday whose close has passed, measured in New York time whatever the
  user's timezone. Rows after it are intraday snapshots: they are dropped
  before caching and before assembly, so the panel ends at
  `min(as_of, last_complete_session)`. A live run before Friday's close
  therefore ends on Thursday, while `panel.as_of` stays the requested date.
  The cache's recorded `requested_end` is capped the same way, so a
  historical run never trusts a fetch that saw only a partial bar.
- **Cache:** one parquet file per ticker in `data/cache/`, with `fetched_at`,
  `last_data_date` and the requested date range in the file's metadata. Every
  cache hit logs the data's age.
  - *Live run* (`as_of` is today): invalid if the fetch is older than
    `cache.max_age_hours`, if it was made before the latest completed
    session's close (so the first run after the close picks up the final
    bar), or if the ticker's last data date is more than
    `cache.max_data_lag_business_days` behind `as_of`.
  - *Historical run*: valid if the cached fetch covered the whole window
    ending at `as_of` and was made after `as_of` (so that day's bar was
    final). Fetch age is irrelevant.
  - In both, a cache whose range starts after the window's start is invalid.
    A refetch requests the union of the needed and the cached range, so live
    and historical runs don't keep evicting each other's history.
  - "Business days behind" counts weekdays in `[last_data_date, as_of)`
    (`business_days_behind`, `is_stale`); §11.1 uses the same helpers.
- **Failures never raise.** A ticker that fails to download, or has no rows
  on or before `as_of`, is left out of `adj_close`/`volume` and recorded in
  `unavailable` with a reason. `portfolio_tickers`/`context_tickers` stay the
  configured tiers; a column's absence plus its `unavailable` entry is the
  signal. For a context ticker that is graceful degradation; for a holding it
  is what `data_quality_router` refetches on and then aborts on.
- **`last_data_date`** is the *stalest holding's* last priced date, which is
  what §11.1's staleness rule checks (context tickers are exempt). With no
  holding present it falls back to the latest date of any ticker.
  **`fetched_at`** is the oldest fetch among the served tickers.

### 10.1 Returns (`core/returns.py`)

```
log_returns[t] = ln(adj_close[t] / adj_close[t-1])
```
Use **adjusted close** — raw close produces a fake −20% "return" on any
dividend or split date, which would then be flagged as an anomaly.

Drop the first NaN row. Context tickers with fewer than `MIN_OBS` (default
250) valid observations are dropped and recorded in `data_quality["missing"]`
and `panel.unavailable`. A *portfolio* ticker below `MIN_OBS` is not dropped:
it stops the run (§11.1, §17), because dropping it would silently
renormalize the weights.

Interface (pure, no I/O):
- `compute_returns(panel, min_observations) -> ReturnsResult(returns, panel,
  dropped)`. `panel` is a copy of the input with dropped context tickers
  removed from `adj_close`/`volume` and added to `unavailable` (the §10.0
  convention); the input is never mutated. `dropped` lists just this step's
  drops, for `data_quality["missing"]`.
- A holding below `MIN_OBS`, or absent from the panel, raises
  `InsufficientHistoryError`, naming every such holding with its row count
  (and the adapter's `unavailable` reason, if any). In the graph it can't
  happen: `data_quality_router` only returns `"proceed"` when
  `short_holdings` is empty, and otherwise ends the run through `abort_run`
  with the same message in `errors` (§11.1). So `compute_risk` doesn't catch
  it; if it were ever raised, that would be a bug worth a traceback.
- `short_holdings(panel, min_observations)` is the same check without
  raising; `data_quality_router` uses it so both agree on what "missing"
  means.
- Gaps are never filled: a missing price gives NaN returns either side of
  it, not a fabricated zero. Non-positive prices become NaN, not ±inf.

### 10.2 Risk metrics (`core/risk.py`)

**Window: the last `lookback_days` rows only.** `returns` from §10.1 holds
`backtest_window` warm-up rows *before* the lookback window (§10.0). Those
rows exist for the backtest's estimation window (§10.3) and are never part
of the reported risk: every metric below, per-asset and portfolio, is
computed on `returns.iloc[-lookback_days:]`. The one exception is the
`change` comparison window, which is also `lookback_days` long but ends
`direction_lag_days` rows earlier, so it reaches that many rows into the
warm-up. NaN returns (gaps) inside a window are dropped, never filled;
`n_observations` counts the valid ones.

Interface (pure, no I/O): `asset_risk(ticker, returns, *, lookback_days,
direction_lag_days) -> AssetRisk` and `compute_asset_risks(returns,
portfolio_tickers, ...) -> dict[str, AssetRisk]`, which covers holdings only
(context tickers never enter the snapshot). Excess kurtosis is pandas'
bias-corrected `kurt()` (0 for a normal).

**Historical VaR** — empirical percentile, sign-flipped to a positive loss:
```
var_95 = -np.percentile(returns, 5)
var_99 = -np.percentile(returns, 1)
```

**Rolling annualized volatility:**
```
vol_20d = returns.rolling(20).std().iloc[-1] * sqrt(252)
```

**Covariance / correlation:** `returns.cov()` and `returns.corr()` over the
full lookback window.

**Portfolio VaR — historical simulation (primary):**
```
w                 = np.array([weights[t] for t in tickers])   # current weights
portfolio_returns = returns[tickers] @ w      # historical series, current weights
portfolio_var_95  = -np.percentile(portfolio_returns, 5)
portfolio_var_99  = -np.percentile(portfolio_returns, 1)
```
Consistent with the per-asset method: no distributional assumption, and
diversification is captured automatically because correlated moves offset
inside each historical day's return before the percentile is taken.

The assumption you *do* carry: current weights are applied retroactively across
the whole window, so this answers "what would today's portfolio have done
historically," not "what did the portfolio actually do." That is the right
question for forward-looking risk, but say it out loud.

**Portfolio VaR — variance-covariance (secondary comparison figure):**
```
portfolio_sigma      = sqrt(w.T @ Σ @ w)
portfolio_var_95_vcv = 1.645 * portfolio_sigma   # 1-day, 95%, zero-mean
```
Computed and displayed alongside the historical figure, never instead of it.
The 1.645 is the 95th-percentile z-score under normality.

**The divergence between the two is a feature, not redundancy.** Var-cov will
understate risk in fat-tailed periods because the normal distribution has thin
tails. Surfacing both and pointing at the gap during a turbulent window
demonstrates you understand *why* the parametric method fails, rather than
just knowing that it does.

*Which* fat tails matters at 95%. With the same variance, a **symmetric**
fat-tailed distribution (Student-t) has a *smaller* 5% quantile than the
normal, so var-cov at 95% reads **higher** there; the understatement only
shows at 99% (t₃: historical 2.6σ vs var-cov 2.3σ at 99%, but 1.36σ vs 1.645σ at
95%). At 95% var-cov reads lower on **crash-type** data: negatively skewed,
with a cluster of large shared losses, which is what turbulent equity windows
look like. A positive `vcv_divergence` is the crash signature; a negative one
on high-kurtosis data is not a bug. `test_portfolio_var_method_consistency`
uses crash-type data, and `test_symmetric_fat_tails_do_not_make_vcv_read_lower_at_95`
pins the symmetric case.

**Rows:** portfolio math uses complete-case days within the window (a day
where any holding has no return is dropped), so the portfolio series, Σ and
the correlations come from the same rows and Σ stays positive semi-definite.
`portfolio_vol = sqrt(wᵀΣw) · sqrt(252)`. Per-asset VaRs in the
diversification benefit are each asset's own `AssetRisk.var_95`.

**Diversification benefit:**
```
sum(w_i * asset_var_95_i) - portfolio_var_95
```
**Don't assert this is positive.** Historical VaR is a quantile, not a
coherent risk measure, and it is not subadditive. On real fat-tailed or
skewed data the historical-simulation benefit can legitimately come out
slightly negative even when every ρ < 1. Log a warning and show it on the
dashboard (it's an interesting result, not a crash).

The alignment sanity check moves to the parametric figure, where the
inequality is guaranteed for long-only weights and any correlations:
```
sigma_i       = per-asset std, looked up BY TICKER
vcv_div       = 1.645 * (sum(|w_i| * sigma_i) - sqrt(w.T @ Σ @ w))
assert vcv_div >= -1e-12
```
`sqrt(wᵀΣw) ≤ Σ wᵢσᵢ` is the triangle inequality, so a negative value means
the weight vector, Σ's column order, and the per-ticker σ disagree. That is
the misalignment bug the original assertion was meant to catch. The code
uses `|wᵢ|`, which is the same for long-only weights and keeps the bound
valid if a config ever holds a short (the loader doesn't forbid negative
weights). It raises `PortfolioAlignmentError` (an `AssertionError` subclass,
not a bare `assert`, so `python -O` can't strip it). The figure is a check,
not a `PortfolioRisk` field.

**Interface (pure, no I/O):** `portfolio_risk(returns, weights, *,
lookback_days, direction_lag_days) -> PortfolioRisk` reads only the `weights`
keys from `returns`, so context tickers can't enter portfolio math.
`compute_snapshot(returns, weights, *, as_of, lookback_days,
direction_lag_days) -> RiskSnapshot` assembles `per_asset` (holdings in
`weights` order) and `portfolio`; `as_of` is `panel.as_of`.

**Changes, for directional claims:**
```
prior = same metrics computed on the window ending direction_lag_days
        (default 20) trading days before as_of
change[metric] = current[metric] - prior[metric]
```
Stored on `AssetRisk.change` and `PortfolioRisk.change`. A point-in-time
snapshot has no notion of "rose" or "fell." Without these the writer has no
basis for any directional statement, and the guardrail's direction check
(§10.5) has nothing to compare against.

### 10.3 Backtest (`core/backtest.py`)

**Rolling out-of-sample VaR** — this is the part people get wrong:
```
for t in range(window, len(returns)):
    var_est[t] = -np.percentile(returns[t-window:t], 5)   # strictly past data
    breach[t]  = returns[t] < -var_est[t]
```
The VaR estimate for day `t` must use only data *before* `t`. Using the full
series makes the test circular.

**Test period = the lookback window.** `returns` here spans the warm-up rows
plus the lookback window (`backtest_window + lookback_days`), so the loop's
test days are exactly the ~504 lookback days and the expected breach count
at 95% is ~25. Run on the lookback window alone, the first 250 days are
consumed as estimation history and only ~254 test days remain, about 13
expected breaches. That makes `low_power_warning` permanent and the
"~25 expected" discussion below false.

**Kupiec proportion-of-failures (likelihood ratio):**
```
n  = number of test days
x  = number of breaches
p  = 1 - confidence           # 0.05
π  = x / n

LR_uc = -2 * ln( ((1-p)^(n-x) * p^x) / ((1-π)^(n-x) * π^x) )
p_value = 1 - chi2.cdf(LR_uc, df=1)
```
Guard the edge cases: `x == 0` or `x == n` puts a `0^0` / `ln(0)` term in the
likelihood. Compute the log-likelihoods with the `0·ln(0) = 0` convention
(`scipy.special.xlogy`) so LR stays finite, then let the three-state rule
below decide, with a note attached:
- `x == 0` → `inconclusive` (caught by the `x < 5` rule; zero breaches says
  the model may be too conservative, but n≈500 can't tell that apart from luck)
- `x == n` → `miscalibrated`. A model breached every day has clearly failed,
  and calling it `inconclusive` would hide the worst possible result.

**Christoffersen independence test** — Kupiec is blind to clustering, and
clustered breaches mean the model fails precisely when it matters. Count
transitions between breach/no-breach days:
```
n_00, n_01, n_10, n_11 = transition counts
π_0  = n_01 / (n_00 + n_01)     # P(breach | no breach yesterday)
π_1  = n_11 / (n_10 + n_11)     # P(breach | breach yesterday)
π    = (n_01 + n_11) / (n_00 + n_01 + n_10 + n_11)

LR_ind = -2 * ln( ((1-π)^(n_00+n_10) * π^(n_01+n_11)) /
                  ((1-π_0)^n_00 * π_0^n_01 * (1-π_1)^n_10 * π_1^n_11) )
p_ind  = 1 - chi2.cdf(LR_ind, df=1)
independent = p_ind > 0.05
```
Edge cases: use `xlogy` here too. If `n_10 + n_11 == 0` (no breach day is
followed by another test day) or `n_00 + n_01 == 0` (every day breached), one
of π_0 / π_1 is undefined. There are no transitions to test, so set
`LR_ind = 0`, `independent = True`, and attach a note, rather than dividing
by zero.
Combined conditional coverage: `LR_cc = LR_uc + LR_ind`, df=2.

**Interface (pure, no I/O):** `rolling_var(returns, *, window, confidence,
lookback_days)` gives the out-of-sample VaR per test day (for the dashboard's
VaR line), `breaches(returns, var)` the breach flags, `kupiec(n, x, p)` and
`christoffersen(breach, alpha)` the two tests, and `evaluate_breaches(...)`
the `BacktestResult` from a breach sequence. `backtest(ticker, returns, ...)`
chains them for one ticker, and `run_backtests(returns, portfolio_tickers,
...)` covers holdings only. The backtest runs at 95% (`BacktestResult.confidence`).

**Gaps:** a test day with no return is skipped (not counted in `n`). An
estimation window uses its valid returns and needs at least `window // 2` of
them, otherwise that test day is skipped too. `note` collects the edge-case
explanations (zero breaches, all breaches, too few test days, no
transitions), joined with "; ". `breach_dates` lists the breached test days;
`evaluate_breaches` fills it when given the date-indexed `breaches` series
(a bare array has no dates, so it stays empty).

**Three-state status, not a boolean** — this is the important part:
```
if n_test_days < 250 or x < 5:   status = "inconclusive"
elif p_value > 0.05 and independent: status = "calibrated"
else:                            status = "miscalibrated"
```

**Low-power caveat, carried in the result object and rendered on the
dashboard:** at n≈500 and 95% confidence you expect ~25 breaches. Kupiec's PoF
test has weak power at that count — it will often fail to reject a genuinely
miscalibrated model, and will occasionally reject a good one. The dashboard
leads with the raw breach count versus expected; the p-value is shown as
supporting detail with the caveat attached, never as a bare pass/fail badge.
Downstream escalation logic must not trigger on the p-value alone (§11.3).

### 10.4 Anomaly detection (`core/anomaly.py`)

**Z-score:**
```
W    = cfg.zscore_window                       # default 60 trading days
base = series.shift(1).rolling(W)              # the W days BEFORE t
z    = (series - base.mean()) / base.std()
flag where |z| > threshold        # default 3.0
severity: |z|>4 high, |z|>3.5 medium, else low
```
`series` is run twice: daily log returns, and `vol_20d`. The baseline
excludes day t (`shift(1)`). Including it lets a spike inflate the std it is
measured against, which shrinks its own z-score; with W = 60 a single
included outlier can never score above ~7.6.

**Isolation Forest:**
```
features = DataFrame({
    "ret":      returns,
    "vol_20d":  rolling_vol,
    "vol_chg":  rolling_vol.pct_change(),
    "volume_z": zscore(volume),
})
StandardScaler().fit_transform(features)
IsolationForest(contamination=C, random_state=42).fit_predict(X)
```
`random_state=42` is non-negotiable — without it the dashboard shows different
anomalies on every refresh with identical input, which looks broken.

**`contamination` must be chosen, not defaulted.** It *is* the flag rate:
`contamination=0.02` on 500 rows returns ~10 anomalies regardless of whether
the window was turbulent or dead calm. Run a sensitivity check across
{0.01, 0.02, 0.05} on one known-turbulent window (e.g. March 2020) and one
known-calm window (e.g. mid-2017), record flag counts and overlap in
`README.md`, and pick from that evidence. Be ready to say what the parameter
does and why you set it where you did.

Also acknowledge: a few hundred daily observations is a small sample for a tree
ensemble. Isolation forest output is treated as a **secondary signal**, which
is what the agreement logic below encodes.

**Detector agreement (`core/anomaly.py::merge_anomalies`)**

The two detectors will disagree often. Disagreement is information, so records
carry an `agreement` field rather than being flattened into one list:

```
same (ticker, date) flagged by both  → agreement="both",
                                       severity promoted one level
flagged by z-score only              → agreement="zscore_only"
                                       (large single-dimension move)
flagged by iforest only              → agreement="iforest_only",
                                       severity clamped to "low"
                                       (unusual combination, weaker evidence)
```

Ranking passed to the Commentary Writer: `both` → `zscore_only` →
`iforest_only`, capped at `top_n_per_asset` (default 3) so the prompt doesn't
drown in low-confidence flags. The agreement label travels through to the
dashboard, so "both detectors agreed" is visibly distinct from "only the forest
saw this."

**Implementation decisions (T2.5):**
- *Window:* both detectors scan the last `lookback_days` rows (the risk
  window, §10.2), holdings only. The warm-up rows feed the trailing
  baselines only, so every lookback day has full history.
- *Severity tiers* (|z| > 4 high, > 3.5 medium) are fixed in code as written
  above; only `zscore_threshold` is in config.
- *Features:* `vol_20d` is the annualized rolling 20-day std; `vol_chg` is
  its day-over-day change; `volume_z` is the trailing (`zscore_window`, day t
  excluded) z-score of **log** volume, since volume is right-skewed. Days
  with a missing feature are left out of the forest's fit.
- *Isolation scores:* `AnomalyRecord.score` for the forest is sklearn's
  `score_samples` (lower = more anomalous). `detect_iforest` returns
  `IForestScan(records, scores)`, where `scores[ticker]` covers **every**
  scored day, not only flagged ones. It goes into state as
  `iforest_scores` (§9). The record's `value` is the day's return, for
  display.
- *Merge:* on a day both flag, the z-score record(s) become `both` with
  severity promoted, and the forest's record is absorbed. `merge_anomalies`
  takes raw detector output (the reducer's contents) and returns the full
  ranked list (agreement → severity → strength → recency). The per-asset cap
  is a separate `top_anomalies(records, top_anomalies_per_asset)` for the
  writer, so escalation's recency filter never loses a record to the cap.

### 10.5 Guardrail (`core/guardrail.py`) — structured, deterministic

**No LLM call in this module.** An LLM verifying an LLM shares failure modes;
that would be a second reviewer, not a guardrail. Everything here is regex,
lookup, and sign comparison.

Text is decomposed per sentence into claims of shape
`(asset, metric, value, direction)`, and each field is checked separately.

**Check 1 — numeric verification**
```
1. Extract candidates:  regex  r'-?\d+\.?\d*\s*%?'  over final text
2. Normalize:           "42.1%" → 0.421 ; "1.6" → 1.6 (÷100 too, against fractions only)
3. Flatten ground truth into {field_path: value} from RiskSnapshot,
   BacktestResult, and AnomalyRecord list
4. Match if within tolerance. **Hybrid, not purely relative** — a purely
   relative 1% band on a VaR of 0.02 is ±0.0002, which fails every
   correctly-rounded figure:
       matched = abs(claim - truth) <= max(rel_tol * abs(truth), abs_floor)
       rel_tol   = 0.01     # 1% of the value
       abs_floor = 0.0005   # 0.05 percentage points
5. Ignore-list: years (1900–2100), the annualization factor 252, and
   window lengths only when written as a window ("20-day", "60d", "250-day",
   "over 5 sessions"). Also not claims: dates, and confidence labels
   ("95% VaR", "VaR at 99%", "99% confidence")
6. Counts are checked, not ignored: n_breaches and n_observations must
   match exactly, expected_breaches within tolerance, for the attributed
   asset
```
An earlier draft ignored `n_breaches` and `n_observations`. The breach count
is the backtest's headline figure (§10.3). Ignoring it would let a fabricated
"41 breaches against 25 expected" pass untouched, which is exactly the claim
a reader is most likely to act on. Window lengths are ignored only in window
phrasing, so "20 breaches" is still checked even though 20 is also a window
size.
Tolerance matters more than it looks — strict equality flags every correctly
rounded number and the guardrail becomes noise you learn to ignore. The
`abs_floor` term matters equally: risk figures are small (VaR ≈ 0.02, not 42),
and relative-only tolerance is far too tight at that magnitude. Both
interpretations are tested (§15) so the implemented behaviour is pinned rather
than inferred.

**Check 2 — attribution**
Resolve the asset each sentence refers to (ticker mention, or carry-over from
the section header in `per_asset`). A value must match the ground truth **for
that asset and that metric**, not merely exist somewhere in the data. This is
what catches "MSFT's VaR is 3.1%" when 3.1% is actually NVDA's — a number that
a naive global match passes cleanly.

**Check 3 — direction**
```
DIRECTION_UP   = {rose, increased, spiked, jumped, climbed, widened, elevated}
DIRECTION_DOWN = {fell, declined, dropped, narrowed, eased, compressed}

for each claim with a direction word:
    actual = sign(snapshot.<asset or portfolio>.change[metric])
    flag if stated direction contradicts actual sign
```
Reversed direction is a total inversion of meaning with zero fabricated digits.
The ground truth is the `change` dict on the snapshot (§10.2), measured over
`direction_lag_days`. The writer sees the same `change` values in its DATA
block, so a directional claim is something it can actually support.

**Reading rules for checks 1–3 (T4.3).** `verify_commentary(text, snapshot,
backtest, anomalies, *, rel_tol, abs_floor) -> GuardrailReport` takes the
final text as `{"portfolio_summary": ..., "<TICKER>": ...}` (or one string,
read as the portfolio summary). `rel_tol` is `guardrail_rel_tol` from config.
`abs_floor` is the 0.0005 constant above. `ground_truth(...)` flattens the
data into facts:

- per-asset values, `n_observations`, and `change.*`;
- portfolio values and `change.*`;
- weights, and the pairwise correlations (each attributed to both tickers);
- the backtest fields;
- each anomaly's `value` and `score`.

Non-finite values are dropped.

- *Numbers.* `%`, `pp` → ÷100, `bps` → ÷10 000, `1.6x` as written. A bare
  number is read as written, and also ÷100 **only against a fraction**
  (`Fact.fraction`): VaR, volatility, returns, rates, weights,
  diversification benefit and divergence, their changes, and the tool results
  in `PERCENT_RESULTS` (the ones DATA shows as percentages) plus
  `worst_day_share`. P-values, test statistics, correlations, ratios,
  z-scores, kurtosis and counts are plain numbers. A bare number with no
  metric named at all is read only as written. Magnitudes are compared,
  because the sign is usually in the words ("fell 2.3%"). An explicitly
  written `-` or `+` must agree with the truth's sign.
- *Metric.* Tried in this order:
  1. A count noun right after the number fixes the metric: "27 breaches" →
     `n_breaches`, "504 observations", "504 test days" → `n_days`, all
     exact.
  2. A metric word right after it: "4.2σ", "25.2 expected".
  3. The nearest metric word before it in its clause, then after it in the
     clause.
  4. The nearest before it in the sentence. A metric inherited this way binds
     like any other: the figure must match that metric's own value. A
     borrowed volatility takes the window its own clause names ("42.1%,
     versus 38.5% over 60 days").

  Clauses break at commas, semicolons, parentheses, and words such as and,
  but, while, as, with, versus, than. Plain "VaR" is the 95% VaR unless the
  sentence carries a "99% level/confidence" label, or a bare "at 99%" comes
  between that mention and the figure ("at 95% stands at 3.28% and at 99% at
  5.25%"). A plain "score" is an anomaly score, and "p 0.02" a p-value. Plain
  "volatility" may
  match `vol_20d` or `vol_60d`, and its *direction* is `vol_20d`'s.
- *Asset.* Tried in this order:
  1. The nearest ticker or "portfolio" before the number in its clause, then
     after it in the clause.
  2. Before it in the sentence.
  3. The section's ticker (carry-over).
  4. After it in the sentence.
  5. Otherwise the portfolio.

  A list of figures after a list of as many holdings pairs with them in order
  ("for MSFT, NVDA and JPM (p-values 0.018, 0.029 and 0.008)"), and a count
  noun after the last figure is every figure's ("24, 22 and 27 breaches").

  Two exceptions. A portfolio-only metric (diversification benefit,
  correlation in aggregate) is the portfolio's whatever ticker is near. A
  per-asset-only metric with no ticker named (kurtosis) is unattributable
  (`asset=None`) and may match any holding.
- *Verdict.* The asset's own value for that metric (level or change) →
  `verified`. Otherwise, another asset's or the portfolio's value for that
  metric → `wrong_asset`. Otherwise → `unverified_number`. This holds even
  when the value equals a different field of the same asset ("NVDA's VaR is
  25%" when 25% is its weight). Figures the writer derived itself, such as a
  prior level (value − change) or a ratio ("1.6× expected"), appear in no
  data and are unverified by design.
- *Direction.* A direction word (the lists above, with inflections such as
  rising, increase, falls) is tied to the nearest metric word in its clause,
  before it first, then after. The exception is a noun form followed by "in"
  or "of" and a metric ("a sharp rise in correlation", "a fall of the
  diversification benefit"): that metric is the subject, whatever comes
  earlier in the clause. Added 2026-12-27 after eval run
  `20261226T205833Z`, where "the 0.02% diversification benefit comes
  alongside a sharp rise in correlation" was read as the benefit rising. It is checked only when that metric has a
  `change` entry for the resolved asset or the portfolio. A negated word ("did
  not rise") is skipped. A number and a direction word in the same clause, on
  the same asset and metric, form one claim, and a number failure takes
  precedence.

**False accepts closed (T6.5, 2026-12-26).** A bare number used to be read
as a percentage against any field, and an inherited metric let it match any
field of the ticker, so a wrong "0.92" could be verified by a p-value of
0.0092. Both are gone (the *Numbers* and *Metric* rules above). Two stored
live runs had passed on such matches: "36 breaches" as XOM's +36% volatility
change, and Christoffersen p-values as XOM's Kupiec p-value. Replaying the 68
stored live texts, every one that passed before still passes. The cost is
that a correct figure placed under another metric's words is now rejected
("...beyond its 99% VaR: MSFT -15.95% against 5.48%", where -15.95% is the
latest return). An explicit `%` can still match a plain field within
`abs_floor`.

**Check 4 — causal claims, split into two categories**

The earlier rule resolved `investigations.get(sentence.asset)` and failed
anything without a match. Since only escalated tickers (max 3) get an
investigation, and portfolio-level sentences have `asset=None`, **every**
portfolio paragraph with causal-sounding language failed on every run with no
path to passing — the self-correction loop would exhaust both retries and
render permanently flagged. That was a structural defect, not a strict check.

```
RELATIONAL  = ("as", "reflecting", "consistent with", "alongside",
               "in line with", "accompanied by")
EXPLANATORY = ("due to", "driven by", "because of", "as a result of",
               "caused by", "on the back of", "in response to")

for each sentence:
    if EXPLANATORY marker present:
        inv = investigations.get(sentence.asset)
        if inv is None:                                 → unsupported_causal
        elif not consistent_with(sentence, inv.hypothesis): → unsupported_causal
        elif not cites_evidence(sentence, inv.evidence_chain): → unsupported_causal
        else:                                           → verified

    elif RELATIONAL marker present:
        # Category A: relationship readable directly from the snapshot.
        # No investigation needed — the correlation matrix and weights
        # are already computed ground truth.
        qs = extract_quantities(sentence)     # e.g. div_benefit, mean_corr
        if not all(q in snapshot_fields for q in qs):    → unverified_number
        elif not relationship_holds(sentence, snapshot): → wrong_direction
        else:                                            → verified
```

**Category A** covers claims like "diversification benefit fell as pairwise
correlations rose" — fully supported by `PortfolioRisk.change`
(`diversification_benefit`, `mean_pairwise_corr`), requiring no investigation.
Verification checks that both quantities exist and that each stated
direction matches the sign of its `change` entry.

**Category B** covers explanatory claims about *why* something moved, which do
require an investigation. "The move appears idiosyncratic; benchmark volatility
was flat and peer correlation fell to 0.31" passes when the hypothesis matches
and the figures trace to the evidence chain.

External-event causation fails in both categories regardless — "volatility rose
due to the Fed's decision" has no supporting data source anywhere in the system.

**Prompt-side counterpart (§12.2):** the writer is instructed to use
EXPLANATORY language only for tickers with an investigation, and RELATIONAL
language elsewhere. Making the guardrail the sole enforcement mechanism
guarantees retry churn on every single run.

**Check 5 — evidence-chain citation verification** *(new)*
Every figure the commentary attributes to an investigation must appear in some
`ToolCall.result_values` for that ticker. The Investigator chose which analyses
to run; it cannot introduce a number no tool returned. This check is what makes
"an LLM decides what to compute but never computes" enforceable rather than
aspirational.

**Reading rules for checks 4–5 (T6.2).** `verify_commentary(...,
investigations=...)` takes `state["investigations"]` (a list) or a dict by
ticker. With none, every explanatory claim fails and relational claims stand
on the snapshot alone. Every check-4 and check-5 claim carries a `note` in
words.

- *Evidence facts.* `evidence_facts(investigations)` flattens each numeric
  `result_values` entry of a non-error `ToolCall` into a fact at
  `<TICKER>.evidence[i].<tool>.<key>` (`[j]` per list item). Ints (counts,
  durations) match exactly. Bools, strings and error results carry no figure.
- *Check 5 on a number.* A number that checks 1–2 left unverified, or gave to
  another asset, is tried against the evidence. The asset's own evidence (any
  investigation's, when the asset is the portfolio) → `verified`. Another
  ticker's evidence, for a number that was unverified → `wrong_asset`. This
  doesn't apply to a number read as a metric no tool returns (VaR, kurtosis,
  weight, diversification and the like): those are checked on the snapshot
  only. A number still unmatched is `uncited_evidence` when its sentence
  speaks for an investigation and its asset has one, or is the portfolio
  while some investigation exists. A sentence speaks for an investigation
  when it is explanatory, states a hypothesis, or names tool evidence
  (benchmark, peers, volume, drawdown, analogs, baseline, investigation,
  clustering) or a ticker a tool returned (the benchmark, the peers).
  Otherwise it is `unverified_number` as before. Matching is by presence in
  the result values, as the rule above says, not by key: a figure is
  traceable or it isn't. A figure verified against the snapshot is
  deterministic data and passes in any sentence.
- *Citing a figure the snapshot also has.* A verified snapshot figure may
  also be the tool result the writer quoted, and check 4 needs to know. In a
  sentence that speaks for an investigation, a verified figure that is one of
  the asset's own tool results, **rounded to the precision written** and
  within the usual tolerance, is matched to that result
  (`matched_field` = `<TICKER>.evidence[i]...`), so the section cites it. The
  same metric limits apply as above (no tool returns VaR, kurtosis and the
  like). Without this, a snapshot value within tolerance took the figure. In
  the 2020-03-16 timed run, SPY's "78.30%" volatility matched NVDA's
  +78.87% `change.vol_20d`, and the peer correlation "0.9206" matched its
  Kupiec p-value of 0.0088 (read as 0.9206%, a reading a p-value no longer
  gets). The section was failed for citing no evidence.
  Rounding, not closeness, decides: "78.87%" is the snapshot's change and
  cites nothing. Outside such a sentence nothing changes, so quoting
  `vol_20d` (equal to a tool's `ticker_vol`) is not a citation.
- *Readings added after the first live writer draft (T6.1).* Each case was
  a correct figure that the guardrail rejected:
  - In a sentence that mentions VaR or confidence, a figure written exactly
    `95%` or `99%` is a confidence label, as in "at 95% stands at 3.28% and
    at 99% at 5.25%". "VaR 95%" is a label in that word order too.
  - A ticker, or a ticker pair, in brackets right after a figure names its
    asset (the first ticker of a pair): "0.7772 (AAPL-MSFT)".
  - Each backtest also yields `expected_breach_rate` = 1 − confidence (5%
    at 95%), and the writer's DATA carries it. "Breach rates above the
    expected 5% level" quotes it.
  - A count noun read as `n_breaches` may match the tool counts
    `breaches_last_20d` and `max_consecutive` too, and `n_days` may match
    `duration_days`.
- *Check 3 next to evidence.* A direction word whose clause names tool
  evidence ("peer correlation rose") is about a tool result, not the
  snapshot's `change`, so check 3 doesn't judge it.
- *Check 4, one claim per sentence, in this order:*
  1. **Outside event.** A sentence that names something no data source in
     the system knows fails as `unsupported_causal`, in either category,
     with or without a marker. That means a word from `EVENT_WORDS`
     (pandemic, COVID, earnings, tariffs, rate cut, news, sentiment...), or
     a capitalized word mid-sentence that is not a holding, a name some tool
     returned, a month, a weekday or one of the commentary's own terms (VaR,
     Kupiec, Investigator...). So `COVID-19`, `Fed` and `S&P` all fail. A
     pair of holdings joined by a hyphen or slash (`JPM-XOM`, DATA's own
     `pairwise_correlation` key) is not an outside name; a pair with any
     unknown part (`JPM-ACME`) still fails. Added 2026-12-27 after eval run
     `20261226T205833Z`, where three correct sentences failed on pair names.
     Naming an event next to a move is an implied cause. The Investigator's
     `reasoning` is not a data source: in the T5.3 live runs it named
     COVID-19 although no tool returned it. A token like `COVID-19` is a
     name, not the figure 19.
  2. **Category B, explanatory.** The sentence has an `EXPLANATORY` marker
     (the list above, plus because, owing to, thanks to, triggered/sparked/
     fuelled/spurred/prompted by, attributable/attributed to, explained by,
     stemming/resulting from, result of), or it uses a hypothesis term:
     idiosyncratic or stock-/company-specific; market-wide, broad-market or
     sector-wide; regime or structural; data error, stale price and the
     like. The assets it is about are the holdings (or "portfolio") named
     before the marker. Failing that, the section's ticker; failing that,
     any holding named; failing that, the portfolio. Each needs, in order:
     - an investigation (the portfolio never has one);
     - a hypothesis other than `inconclusive`. An inconclusive one supports
       no cause, but a sentence about it that states no cause passes;
     - no contradiction: the sentence doesn't state another hypothesis or
       deny this one. A term is denied when a negation precedes it in its
       clause, or right before it: "not", "rather than", "instead of",
       "unlike", "whether", "ruled out";
     - the hypothesis stated;
     - a figure from that investigation's evidence, verified by check 5
       anywhere in the same section.
  3. **Category A, relational.** The sentence has a `RELATIONAL` marker (the
     list above, plus amid and coinciding with). "As" counts only as a
     conjunction: not "as of", "such as", "as well as", "as high as",
     "as expected", or "seen/defined/flagged... as". The sentence splits
     at its markers, and a sentence-initial marker's phrase ends at its
     comma. Every part must name data: a metric, a holding, a figure, a
     backtest or anomaly word (calibrated, independent, anomaly...), or,
     for an investigated asset, tool evidence. "Volatility eased as markets
     calmed" fails. `extract_quantities` and `relationship_holds` in the
     sketch above are checks 1 and 3 on the same sentence, so a missing
     figure stays `unverified_number`, a reversed direction stays
     `wrong_direction`, and the relational claim itself is `verified`.

```
passed = (no unverified numbers) and (no attribution errors)
         and (no direction errors) and (no unsupported causal claims)
         and (no uncited evidence references)
```
On failure, the self-correction cycle returns the specific failed claims to the
writer (max 2 retries) before rendering with flags.

**Self-correction cycle, as built (T6.4).** `correction_router` (in
`graph/routers.py`, deterministic) follows `guardrail_check`:
- the check passed, or there was nothing to check → END;
- it failed at the cap (`correction_attempts` = `max_corrections`, config,
  2) → END, and the final text renders with the guardrail's flags;
- it failed below the cap, but the failures in the writer's sections are the
  same set (section, sentence, status and reason) as the last round was sent
  (`correction_failures` in state) → END, flagged the same way: the writer
  didn't or couldn't fix them;
- otherwise → back to `write_commentary`.

When only the reviewer's `added_observation` failed, the set is empty. The
first time, that still gets a round: the writer can't edit the reviewer's
text, but it is sent the reviewer's point (below) and can work it into a
section. The prompt then says its sections passed and lists no failed claim.
If the set comes back empty again, the run ends.

The repeat exit was added after the 2020-03-16 timed run (2026-12-06), where
two rounds of about 25 s each had nothing the writer could fix; that run
predates sending the reviewer's point back.

The writer node knows a correction round by the failed `guardrail` in state.
It increments `correction_attempts` and passes `commentary.correction_from(...)`
to the writer. That carries the writer's sections of the text that failed
(reviewer revisions included) and one line per failed claim
(`commentary.failure_lines`): section,
sentence, status and reason. The reason is the claim's `note` (checks 4–5)
or a description built from its fields (checks 1–3, `describe_failure`). A
failure inside the reviewer's `added_observation` isn't sent back, because
the new draft is reviewed afresh. If the review that preceded the failed check
was a `commit`, its `added_observation` goes back as a REVIEWER'S POINT to work
into the right section, in the writer's own words, even if a sentence of it
also failed the check. Before
2026-12-06 it was dropped, so each new draft lost it and the reviewer added it
again, round after round (eval run `20261206T092808Z`). The prompt asks for the commentary
rewritten with every listed claim fixed or removed, and every other sentence
kept. Each round is writer + reviewer + guardrail, so the worst case adds
4 LLM calls (requirements §4.6a, §17.1). If a correction round's writer call
fails, the node sets `correction_failed` and leaves `draft`, `review`,
`final_commentary` and `guardrail` alone. `after_writer` then ends the run
on the last checked text, still flagged, instead of losing it. The review
log gets one line per round, with `correction_attempt`.

## 11. Router logic (`graph/routers.py`)

Routers are pure functions of `(state, cfg)`: no LLM, no I/O, no state
writes. `cfg` is the run's `RiskPilotConfig`, which is not part of
`RiskPilotState`; `graph/build.py` binds it with `functools.partial`, so
LangGraph sees a one-argument edge function. Nodes that need config take it
the same way.

### 11.1 `data_quality_router(state, cfg) -> str`

```
lag = cfg.cache.max_data_lag_business_days          # 3
missing = short_holdings(panel, min_observations)   # core/returns.py;
                                                    # every holding if no panel
if state["refetch_count"] >= 1:                     # loop guard
    return "abort" if missing else "proceed"
if prices is None or len(prices) == 0:   return "refetch"
if missing:                              return "refetch"
if is_stale(panel.last_data_date, as_of, lag): return "refetch"  # stale cache
if a holding's last 5 prices are equal:  return "refetch"   # frozen feed
return "proceed"
```
"missing" is `core.returns.short_holdings`, the exact check `compute_returns`
raises `InsufficientHistoryError` on, so the router and the returns step
agree on which holding is unusable. "Stale" is `market_data.is_stale` on
`panel.last_data_date` (the stalest holding's last priced date, §10.0).

**Frozen feed** (`FROZEN_FEED_DAYS = 5` in `graph/routers.py`) means a
holding's *trailing* five valid prices are identical: a feed that stopped
updating and repeats its last value, which a refetch can fix. A flat stretch
deeper in the window that has since moved again is history, not a frozen
feed, and doesn't trigger a refetch.

After the single refetch, staleness and frozen feeds no longer matter: the
run proceeds on the best data available. Only a still-missing holding stops
it.
Staleness is measured from `state["as_of"]`, not today — otherwise every
historical eval case reads as stale and triggers a pointless refetch. The lag
comes from the same config value the cache uses, so the router and the cache
can't disagree about what "stale" means. Only portfolio tickers are checked;
context tickers are exempt (requirements §4.1).

`"abort"` routes to the `abort_run` node (`graph/nodes.py`), which writes
one error to `state["errors"]` naming every missing holding with its
observation count and the adapter's `unavailable` reason (the same message as
`InsufficientHistoryError`), then goes to END. The edge itself can't write
state.
Portfolio math without a holding would mean renormalizing the weights, and
§16 forbids that, so the run stops with a clear error instead of producing
quietly wrong numbers.

### 11.2 `anomaly_method_router(state, cfg) -> str`

```
n      = min(asset.n_observations for asset in snapshot.per_asset.values())
kurt   = max(asset.excess_kurtosis for ...)
miscal = any(r.status == "miscalibrated" for r in backtest.values())

if n < cfg.min_observations:               return "zscore"  # too few rows
                                                            # (250) to fit
                                                            # a forest
if kurt > cfg.fat_tail_kurtosis or miscal: return "both"    # fat tails / bad
                                                            # VaR → look harder
return "zscore"                                             # near-normal:
                                                            # z-score is valid
```
`"both"` dispatches the `zscore` and `iforest` nodes in parallel; both
append to the `anomalies` reducer. A NaN kurtosis (a constant series) is
skipped in the max: it says nothing about fat tails.

**Why there is no iforest-only branch.** An earlier draft returned
`"iforest"` by default. That contradicted the router's own rationale (below):
z-score is the method whose validity depends on normality, so near-normal
data is exactly when it can run alone, and fat tails are when the
distribution-free forest is *added*. Dropping z-score on the cleanest data
also made escalation path (a) unreachable on those runs. One consequence to
state: on near-normal runs the forest doesn't run, so path (b) can only fire
on fat-tailed or miscalibrated windows, which is where multivariate outliers
are worth chasing anyway.

**`fat_tail_kurtosis` must be tuned, not set to 3.** Daily single-stock
returns commonly show excess kurtosis above 3 over a two-year window, and the
router takes the *max* across holdings. With a threshold of 3 it would return
`"both"` on nearly every run, making it a constant dressed up as a decision.
Report the branch split across the eval set. If one branch takes more than
~85% of cases, retune the threshold or say plainly that the router doesn't
discriminate on this universe.

**Tuned (T3.1, 2026-12-06, on the 18 eval cases): `fat_tail_kurtosis: 25`.**
Miscalibrated backtests alone send 15 of 18 cases to `"both"` at any
threshold, so kurtosis can only add to that branch. At 6.0 the split was
18/0, a constant. Any value above 21.3, the highest max-kurtosis among the
3 cases with no miscalibrated holding, gives 15/3 (83% `"both"`), under the
85% guard. Said plainly: on this universe the router discriminates through
miscalibration, not kurtosis. At 25 the kurtosis condition fires on 2 cases
that were already miscalibrated, so it is redundant on this set. The 3
`"zscore"` cases are low-volatility periods. Escalations are unchanged from
6.0 (the forest found no path-(b) outlier in those 3). The split is
in-sample: tuned and reported on the same set. Making the router
discriminate more would mean narrowing "miscalibrated" (Christoffersen
flags clustered breaches even in calm windows, T3.2), a design change for
the owner.

Note `status == "miscalibrated"` — an `inconclusive` result must **not**
trigger the extra path. Treating "we couldn't tell" as "something's wrong"
routes on noise.

Reasoning to have ready: z-score assumes approximate normality, so when excess
kurtosis is high its ±3σ threshold is unreliable and the distribution-free
method should run alongside it. Both conditions derive from upstream
computation, which is what makes this a branch on results rather than a config
flag.

**Framing, stated plainly:** this is a deterministic rule-based router, not
autonomous judgment. The alternative — handing a data summary to an LLM and
asking it to pick a method with a rationale — would add latency, cost,
nondeterminism, and a new failure surface to a decision three comparisons
already make reliably. Declining to use an LLM here *is* the design decision.
If asked "why isn't this agentic," the answer is that the word describes
LangGraph's branching, and the branch logic is intentionally deterministic.

### 11.3 Escalation router — OR-gated with priority tiers

Escalation dispatches the Investigator, so this rule determines whether the
architecture's centerpiece runs at all. The earlier AND-gate had two defects
that would have kept it nearly dormant; both are corrected here.

```python
def escalation_eligible(ticker, anomalies, backtest, cfg) -> Optional[Trigger]:
    # Paths (a) and (b) only consider anomalies from the last
    # recency_window_days trading days — see "Why recency" below.
    a = [r for r in anomalies_for(ticker)
         if r.observed_on >= nth_trading_day_back(as_of, cfg.recency_window_days)]

    # (a) confirmed univariate spike
    if any(r.severity == "high" and r.agreement in ("both", "zscore_only")
           for r in a):
        return Trigger("anomaly_high", priority_base="medium")

    # (b) extreme multivariate outlier — the iforest escape hatch.
    # Any recent day the forest flagged (iforest_only OR both), judged by
    # its isolation score for that date. The percentile is taken over the
    # FULL window's scores; only the candidate day has to be recent.
    if any(r.agreement in ("iforest_only", "both")
           and forest_score(r) <= percentile(iforest_scores[ticker],
                                             cfg.iforest_escalation_percentile)
           for r in a):
        return Trigger("iforest_extreme", priority_base="medium")

    # (c) window-level model failure, no anomaly required
    bt = backtest.get(ticker)
    if bt and bt.status == "miscalibrated" and \
       bt.n_breaches > 1.5 * bt.expected_breaches:
        return Trigger("backtest_failure", priority_base="low")

    return None


def priority(trigger, backtest, ticker) -> str:
    bt = backtest.get(ticker)
    corroborated = bt and (bt.n_breaches > 1.5 * bt.expected_breaches
                           or not bt.independent)
    if trigger.source in ("anomaly_high", "iforest_extreme"):
        return "high" if corroborated else "medium"
    return "low"
```

**Why recency.** Detection scans the whole ~500-day window; escalation asks
whether something is happening *now*. Without the filter the gate is always
open: path (b) is a percentile of the ticker's own scores, so ~2–3 days in
the window always qualify by construction, and a |z| > 4 day somewhere in two
years of a single stock is near-certain. Every ticker would be eligible on
every run and the calm-window cases could never escalate "none or few."
Older anomalies still go to the writer and the dashboard; they just don't
dispatch an investigation. Path (c) is window-level and is not filtered.

**Why OR, not AND.** The anomaly signal describes *one day*; the backtest
signal is a property of the *entire ~500-day window*. A single sharp day will
almost never move a 500-day breach count by 50% or flip a clustering test, so
requiring both meant a genuinely interesting event was filtered out whenever
the rest of the window was unremarkable — which is most of the time. Backtest
evidence is legitimate *context* that raises priority; there was never an
argument for making it a *precondition*.

**Why (b) exists.** §10.4 clamps `iforest_only` records to `severity="low"` by
design, so under the old rule they could never satisfy a high-severity
precondition. The only anomalies able to escalate were ones z-score also
caught — structurally excluding the exact multivariate outliers the isolation
forest was added to find. Severity and escalation-eligibility are now
decoupled: severity stays clamped for *display and ranking* (an iforest-only
flag genuinely is weaker evidence and shouldn't outrank a confirmed spike in
the commentary), while an isolation score in the extreme tail is independently
eligible to trigger a look.

**Path (b) is judged by the forest score, not the agreement label.** It
applies to any day the forest flagged, `iforest_only` or `both`. An earlier
version only looked at `iforest_only` records. That left a gap: a day in the
forest's extreme tail that z-score also flagged mildly (3 < |z| ≤ 3.5)
merges as `both` at `medium` severity, which is too low for path (a) and was
excluded from path (b). The strongest kind of evidence, both detectors
agreeing with an extreme isolation score, escalated by neither route. A
`both` record carries the z-score's score, so path (b) looks up that day's
isolation score in `iforest_scores`.

The percentile is deliberately tighter than `contamination` — 0.5% versus 2% —
so this path fires rarely rather than on every routine forest flag: ~2–3
qualifying days per ticker per 500-day window, of which a given run sees one
inside the 5-day recency window only a few percent of the time.

**Why (c) exists.** A model breaching 40 times when 25 were expected is a real
problem on a day with no anomaly at all. The old rule made this unreachable.
It escalates at `low` priority, and `check_breach_clustering` plus
`check_data_integrity` are well suited to investigating it.

A Kupiec p-value alone remains deliberately **not** a trigger — path (c)
requires both a `"miscalibrated"` status and a substantial breach excess. At
n≈500 that test is noisy in both directions (§10.3), and letting a borderline
p-value dispatch an investigation would import its noise.

**Tune against the eval set.** If fewer than ~5 of the 18 eval cases escalate,
the thresholds are too tight and the ablation study (§14.3) measures nothing.
Report the escalation rate and where the parameters landed.

**Implementation decisions (T3.2):**
- *Where it lives:* eligibility, priority and ranking are pure functions in
  `core/escalation.py` (thresholds passed in, no config import). The
  `select_escalations` node in `graph/nodes.py` calls them and writes
  `escalations` + `escalated_tickers`. `escalation_router` (the `Send`
  edge, T5.2) only reads them.
- *Input:* `state["merged_anomalies"]`, written once by the
  `merge_anomalies` node (T3.3). `state["anomalies"]` is the raw reducer,
  and `merge_anomalies` isn't idempotent, so nothing merges it twice. Only
  `portfolio_tickers` are considered.
- *Recency:* `nth_trading_day_back` is `recency_cutoff(returns.index, N)`,
  the first of the last N rows of the returns index. That index is the data's
  own trading calendar, so holidays are skipped. A live run before the close
  counts back from the last completed session.
- *Path (b) threshold:* `np.quantile(scores, iforest_escalation_percentile)`,
  where the percentile is a fraction. Path (a) uses the strongest recent
  qualifying record, and path (b) uses the day with the lowest isolation
  score (read from `iforest_scores` by date for a `both` record), stored as
  `trigger["iforest_score"]`. Path (b)'s ranking strength is −that score.
- *Ranking:* priority, then the triggering anomaly's severity (path (c) has
  none and ranks last), then strength (|z|; −score for the forest; for path
  (c) `n_breaches / expected_breaches`), then portfolio order.
- *`trigger`* holds `path` ("a"/"b"/"c"), `anomaly` (the record, or None),
  `backtest`, `recent_since`, `corroborated`, and for path (b)
  `iforest_threshold`.
- *Real data (2026-12-05, `eval/escalation_check.py`):* on 2020-03-20, 5
  holdings are eligible (4 by path (a), 1 by (c)) and 3 are dispatched. On
  2017-06-30, none are eligible. Across 113 month-end dates (2017-06 to
  2026-10), 48% dispatch at least one holding. Path (a) fires on 24 dates,
  (b) on 1, and (c) on 33. Path (b) is rare because the forest's extreme
  days are nearly always z-score days too, so they merge as `both` and go
  through path (a). That sweep predates the fix above: under the old rule, a
  `both` record with 3 < |z| ≤ 3.5 could take neither path even with an
  extreme isolation score. That happened on 3 of the 21 extreme forest days,
  and 2 of those holdings had no other path. Decided 2026-12-06: path (b)
  now covers `both` records (see "Path (b) is judged by the forest score").
  Rerun `eval/escalation_check.py` to get the new path counts.

## 12. LLM agents

### 12.0 Risk Investigator subgraph (`agents/investigator.py`, `graph/subgraph.py`)

#### Diagnostic toolbox (`core/diagnostics.py`)

Eight pure functions. No LLM, no network, no I/O beyond the DataFrames already
in state. Each answers exactly one question and returns a `ToolCall` with both
a human/LLM-readable `result_summary` and a machine-checkable `result_values`
dict — the latter is what the guardrail verifies citations against.

Every signature is split by the `*`. Before it are the **LLM arguments**,
drawn only from `ticker`, `date` (YYYY-MM-DD) and `window` (trading days,
5–250). The Investigator chooses these, `ToolCall.args` records them as sent,
and the no-repeat signature is built from them. After it, keyword-only, is
the **context**: `panel`, `returns`, `backtest`, `peers`, `benchmark`. These
come from `InvestigationState`, which the `Send` payload seeds, and never
from the LLM.

```python
def compare_to_benchmark(ticker, date, *, returns, benchmark) -> ToolCall
    # 20-day vol of each on the date; benchmark_elevated compares the
    # benchmark's vol with its baseline (see below)
    # → {"ticker_vol", "benchmark_vol", "ratio", "benchmark_baseline_vol",
    #    "benchmark_elevated": bool, "ticker_return", "benchmark_return"}

def check_peer_correlation(ticker, window, *, returns, peers) -> ToolCall
    # mean correlation with each available peer over the last `window` rows,
    # vs the BASELINE_DAYS rows before them; breakdown = delta ≤ -0.3
    # → {"corr_current", "corr_baseline", "delta", "breakdown": bool,
    #    "peers_used": [..], "peers_missing": [..],
    #    "corr_current_by_peer": [..], "corr_baseline_by_peer": [..]}
    # peers == []            → error no_peer_group
    #                          "no peer group configured for {ticker}"
    # no peer has data       → error peer_data_unavailable
    #                          "peer data unavailable for {ticker}: ..."
    # some peers missing     → runs on the rest, lists them in peers_missing

def recompute_vol(ticker, date, *, returns) -> ToolCall
    # windows fixed at 10/20/60 (the result keys name them); each vs its
    # own baseline. vol_20d/vol_60d use AssetRisk's definition, so at as_of
    # they equal the snapshot's figures
    # → {"vol_10d", "vol_20d", "vol_60d", "baseline_{10,20,60}d",
    #    "ratio_{10,20,60}d", "survives_all": bool}  (elevated at every window)

def check_volume_profile(ticker, date, *, panel) -> ToolCall
    # needs: panel.volume[ticker]   ← REQUIRES the volume column
    # volume on the date vs the mean of the 20 sessions before it
    # → {"volume", "avg_20d", "ratio", "confirmed": bool}  (ratio ≥ 1.5)

def find_historical_analogs(ticker, date, window, *, returns) -> ToolCall
    # pattern = the `window`-day stretch ending on `date` (definition below)
    # → {"pattern_return", "pattern_vol", "analog_dates": [..],
    #    "analog_distance": [..], "analog_return": [..], "analog_vol": [..],
    #    "subsequent_20d_vol": [..], "mean_outcome", "mean_persistence"}

def decompose_drawdown(ticker, window, *, panel) -> ToolCall
    # needs: panel.adj_close[ticker]   ← price levels, not returns
    # the largest peak-to-trough drawdown in the last `window` rows; the
    # worst day's share of its log decline decides the shape
    # → {"max_dd", "peak_date", "trough_date", "duration_days",
    #    "worst_single_day" (signed simple return), "worst_day_date",
    #    "worst_day_share", "shape": "shock"|"grind"|"none"}
    # share ≥ 0.5 → "shock"; "none" when every close is a new high

def check_breach_clustering(ticker, *, backtest, returns) -> ToolCall
    # needs: backtest[ticker].breach_dates  ← threaded into InvestigationState;
    #        returns[ticker] only as the test-day calendar for runs
    # → {"n_breaches", "expected_breaches", "n_days", "breach_dates": [..],
    #    "max_consecutive", "breaches_last_20d", "p_value_ind",
    #    "clustered": bool}  (= Christoffersen rejects independence)

def check_data_integrity(ticker, date, *, panel) -> ToolCall
    # needs: panel.adj_close AND panel.volume, ±10 sessions around the date
    # → {"gaps", "zero_volume_days", "repeated_prices", "gap_dates",
    #    "zero_volume_dates", "repeated_price_dates", "suspect": bool}
    # suspect = any gap, any zero-volume day, or ≥ 2 repeated closes
```

**Dependency summary.** These are the context arguments each tool takes from
state:

| Needs | Tools |
|---|---|
| `returns` only | `recompute_vol`, `find_historical_analogs` |
| `returns` + context tickers | `compare_to_benchmark` (`benchmark`), `check_peer_correlation` (`peers`) |
| `panel` (prices/volume) | `check_volume_profile`, `decompose_drawdown`, `check_data_integrity` |
| `backtest` (+ `returns` as calendar) | `check_breach_clustering` |

Context tickers are why the fetch covers a two-tier universe (§ requirements
4.1). These tools need series for tickers the user never selected, and
`core/` may not perform I/O to get them.

**Dispatch.** `TOOLS` maps each name to a `ToolSpec(fn, llm_args, context,
description)`, read off the signature. `call_tool(name, args, state)` is what
`tool_node` calls (T5.1). It checks `args` against `llm_args`: an unknown
tool, a missing argument, or an unexpected one is an error result. A key that
names context (say `"returns"`) counts as unexpected, so the LLM can't
substitute its own data. `call_tool` then injects each context key from
`state`. `description` (the docstring's first paragraph) feeds `TOOL_SCHEMA`.

**Shared conventions.**
- *Dates* resolve to the last row on or before them, so a weekend snaps to
  Friday, and the resolved date is returned as `date`. A date before the data,
  or more than 4 calendar days past the last row, is `bad_args`.
  Returns-based tools resolve against the ticker's valid returns. Panel-based
  tools resolve against the panel's calendar, so a day the ticker missed shows
  up as a gap instead of being skipped. A window without a date ends on the
  last row (`as_of`).
- *Baseline / "elevated".* A rolling vol is elevated when it is at least 1.5×
  the median of the same rolling vol over the 250 rows *before the window
  starts*. The spike under investigation is never part of its own baseline.
- *Thresholds* (1.5× elevated, −0.3 correlation breakdown, 1.5× volume, 0.5
  shock share, ±10-session integrity scan, ≥2 repeated closes) are constants in
  `core/diagnostics.py`, not config. They label results, they don't gate the
  pipeline, and every flag ships with the raw figures behind it.

**What "pattern" means in `find_historical_analogs`.** The pattern is the
ticker's `window`-day path ending on `date`, reduced to two features: the
cumulative log return over those days, and the log of their annualized
realized vol. Together these say how far the price went and how violently.
Each feature is standardized by its mean and std over the ticker's history up
to `date`. A candidate is any earlier `window`-day stretch whose 20-day
aftermath ends before the pattern's window starts, so every outcome was
already known on `date` and no row after `date` is read. The 3 candidates
nearest in Euclidean distance are taken greedily, skipping any whose window
overlaps one already chosen. Each analog's outcome is the annualized vol of
the 20 sessions after it. `mean_outcome` averages these, and
`mean_persistence` averages outcome ÷ the analog's own window vol: near 1
means the vol persisted (regime-like), well below 1 means it faded
(shock-like). Fewer than 3 non-overlapping candidates returns those found,
with a note. None is `insufficient_data`.

**Errors.** Each tool returns a structured error rather than raising. A tool
failure is evidence too ("peer data unavailable", "data integrity check
couldn't run") and must not kill the investigation. An error `ToolCall` has
`error` set to a code and `result_values == {"error": code, "message": ...}`.
The codes are `bad_args`, `unknown_tool`, `context_unavailable` (state lacks
what the tool needs, which is a dispatch bug), `data_unavailable` (carrying
the fetch's reason from `panel.unavailable` where the tool has the panel),
`no_peer_group`, `peer_data_unavailable`, `insufficient_data`, and
`internal_error` for anything unexpected. `result_values` holds only JSON
values (floats, ints, bools, ISO date strings, lists), so it goes to
`investigator_log.jsonl` as is.

#### The loop

As built (T5.1, `graph/subgraph.py`). Nodes take `(state, cfg, llm)`;
`build_investigator(cfg, llm)` binds them with `functools.partial`, and `llm`
is anything with `LLMClient.call`'s shape (tests pass a scripted fake).
`MAX_ITERATIONS` is `investigator.max_iterations`, the repeat limit
`investigator.repeat_call_limit`.

```python
def investigator_node(state, cfg, llm) -> dict:
    if state["iteration"] >= MAX_ITERATIONS:
        return {"pending_tool": None, "pending_args": None}   # → conclude,
                                                    # no LLM call at the cap
    response = llm.call(render_prompt(state), stage="investigator",
                        errors=errors)
    # {"action": "call_tool"|"conclude", "tool": .., "args": {..},
    #  "working_hypothesis": .., "working_confidence": .., "reasoning": ..}
    # No response, a reply that isn't a JSON object, or an action that is
    # neither → {"error": ..., "pending_tool": None}: the investigation ends
    # with terminated_by="error". Otherwise the turn appends
    # (hypothesis, confidence) to hypothesis_trace and records reasoning and
    # model. "conclude" clears pending_tool; "call_tool" sets pending_tool /
    # pending_args to what was sent, unchecked: an unknown tool or bad args
    # is call_tool's to report, as evidence (§17).


def tool_node(state, cfg) -> dict:
    sig = call_signature(state["pending_tool"], state["pending_args"])
    if state["called_signatures"].count(sig) >= REPEAT_CALL_LIMIT:
        return {"evidence": [ToolCall(
            tool=state["pending_tool"], args=state["pending_args"],
            result_summary="Already called 2× with these arguments; not run "
                           "again. Use different arguments or conclude.",
            result_values={"error": "repeat_call", "message": ...},
            changed_hypothesis=None, error="repeat_call")],
            "iteration": state["iteration"] + 1}   # a refusal costs a turn

    # call_tool checks the LLM's args and injects panel/returns/backtest/
    # peers/benchmark from state; it never raises.
    call = call_tool(state["pending_tool"], state["pending_args"], state)
    # changed_hypothesis stays None here: the LLM hasn't seen this result
    # yet, so whether it changes the hypothesis isn't known until next turn.
    return {"evidence": [call],
            "called_signatures": [sig],
            "iteration": state["iteration"] + 1}


def label_efficiency(evidence, trace) -> list[ToolCall]:
    # trace[i] = (hypothesis, confidence) after LLM turn i. evidence[i] was
    # requested in turn i and its result is first seen in turn i+1.
    return [replace(call, changed_hypothesis=(trace[i + 1] != trace[i])
                    if i + 1 < len(trace) else None)
            for i, call in enumerate(evidence)]


def conclude_node(state, cfg, llm) -> dict:
    # Builds InvestigationResult on EVERY path, calling label_efficiency once.
    #   error set, timed_out    → "error", the latest working hypothesis
    #                             (as on the cap); inconclusive / low if
    #                             no LLM turn had replied
    #   error set, otherwise    → "error", inconclusive / low (the call
    #                             failed or the reply was unusable)
    #   iteration >= MAX        → "iteration_cap", the latest working
    #                             hypothesis (held before the last result)
    #   otherwise               → "concluded", the LLM's conclusion
    # A label outside the schema becomes inconclusive / low, with a note in
    # reasoning. n_iterations = iteration (tool turns, refusals included).


def investigation_router(state, cfg) -> str:
    if state.get("result"):                    return END
    if state.get("pending_tool") is None:      return "conclude"
    if state["iteration"] >= MAX_ITERATIONS:   return "conclude"
    return "tools"
```

Wire it:
```python
sub = StateGraph(InvestigationState)
sub.add_node("investigator", partial(investigator_node, cfg=cfg, llm=llm))
sub.add_node("tools", partial(tool_node, cfg=cfg))
sub.add_node("conclude", partial(conclude_node, cfg=cfg, llm=llm))
sub.set_entry_point("investigator")
sub.add_conditional_edges("investigator", partial(investigation_router, cfg=cfg),
                          {"tools": "tools", "conclude": "conclude", END: END})
sub.add_edge("tools", "investigator")        # ← THE CYCLE
sub.add_edge("conclude", END)
investigator_graph = sub.compile(checkpointer=checkpointer)
```

A capped run takes 14 graph steps (7 investigator, 6 tools, 1 conclude),
inside `recursion_limit` 25. `render_prompt` fills
`prompts/investigator.txt` (below); `investigation_result(state, cfg)` is
`conclude_node`'s result-building, which the wrapper reuses on a timeout.

#### Runtime fan-out

```python
def select_escalations(state: RiskPilotState) -> dict:      # a NODE
    ranked = _rank_by_priority(state)[:MAX_INVESTIGATIONS]   # list[Escalation]
    return {"escalations": ranked,
            "escalated_tickers": [e.ticker for e in ranked]}


def escalation_router(state: RiskPilotState, cfg):          # an EDGE
    escalated = state.get("escalations") or []
    if not escalated:
        return "write_commentary"   # nothing to investigate (T6.1)
    return [Send("investigate", investigation_payload(e, state, cfg))
            for e in escalated]


def investigation_payload(e, state, cfg) -> InvestigationState:
    return {"ticker": e.ticker,
            "trigger": e.trigger,
            "priority": e.priority,
            "snapshot": state["snapshot"],
            "returns": state["returns"],      # FULL universe
            "panel":   state["panel"],        # prices + volume
            "backtest": state["backtest"],
            "peers":   list(peer_map.get(e.ticker, ())),
            "benchmark": benchmark_ticker,
            "evidence": [], "iteration": 0, "called_signatures": [],
            "hypothesis_trace": []}
```
Both are in `graph/routers.py` (T5.2); `peer_map` and `benchmark_ticker`
come from `cfg.thresholds.investigator`. The frames are passed by
reference, not copied: the subgraph only reads them.
`panel`, `backtest`, `peers`, and `benchmark` are all required. An earlier
draft passed only `snapshot` and `returns`, which left three of the eight tools
unable to run and both context-ticker tools with nothing to compare against.
N subgraph instances, N unknown until runtime. Results merge back into
`state["investigations"]` through the `operator.add` reducer. This is the
clearest single answer to "why does this need LangGraph."

**Ranking lives in a node, not the router.** A conditional-edge function
can only choose where to go next; it cannot write state. If the ranking ran
inside `escalation_router`, `escalated_tickers` would never be set, and the
writer prompt's `ESCALATED:` line (§12.2) would always be empty.

**`investigate` is a wrapper node, not the compiled subgraph itself**
(`graph/nodes.py`):
```python
def investigate(payload: InvestigationState, cfg, investigator) -> dict:
    try:
        final = investigator.invoke(
            payload, config={"recursion_limit": RECURSION_LIMIT})
        result = final["result"]
    except Exception as e:          # this ticker only; other branches run on
        result = unavailable_investigation(payload["ticker"], str(e))
    return {"investigations": [result]}   # ONLY the reducer key

graph.add_node("investigate", partial(investigate, cfg=cfg,
                                      investigator=build_investigator(cfg, llm)))
```
`unavailable_investigation` is an `inconclusive`/`low` result with
`terminated_by="error"`, no evidence, and the failure in `reasoning`
("Investigation unavailable: ..."). It covers the subgraph raising and
`recursion_limit` being hit. A failed LLM call doesn't reach it: the
subgraph handles that itself (T5.1).
Adding `investigator_graph` directly as the node breaks in two ways:
1. A subgraph node writes back every key it shares with the parent schema:
   `snapshot`, `returns`, `panel`, and `backtest`. Those parent keys have no
   reducer, so when two or more `Send` branches finish in the same step,
   LangGraph raises `InvalidUpdateError`, because a non-reducer key can take
   only one value per step.
2. The subgraph's output key is `result`, which the parent schema doesn't
   have, so nothing would reach `investigations`.

The wrapper returns only `investigations`, which has the `operator.add`
reducer, so N parallel branches merge cleanly.

**Wiring (T5.2).** `build_graph(cfg, *, fetch, llm=None)`. With an `llm`
(an `LLMClient`, or a fake in tests) the edge after `select_escalations` is
`escalation_router`. Since T6.1 both `investigate` and the no-escalation
branch go to `write_commentary`. Since T6.3 the run continues
`write_commentary → review_commentary → guardrail_check`, and since T6.4
`correction_router` sends a failed check back to `write_commentary` (at most
`max_corrections` times, and only while a round could change something) or
ends the run (§10.5). Every `Send` branch
finishes in the same step, so the writer runs once, after all of them.
`build_graph`/`run` take `review_log=` (a `ReviewLog` in real runs). With `llm=None`, the default, the graph ends after
`select_escalations` with `escalations` written and no investigations. So
the dashboard and `python -m riskpilot.graph.build` make no paid calls.

#### Prompt (`prompts/investigator.txt`)

```
You are investigating why {ticker} was flagged for elevated risk.

CONTEXT
Run date (as_of): {as_of}. No data exists after this date.
Benchmark: {benchmark}. Configured peers of {ticker}: {peers}.

TRIGGER
{trigger}

EVIDENCE GATHERED SO FAR
{evidence}

AVAILABLE TOOLS
{tools}

Tool arguments: "ticker" is a symbol, "date" is YYYY-MM-DD (a non-trading
day snaps back to the session before), "window" is a number of trading days
from 5 to 250. Give exactly the arguments a tool lists; the data is supplied
for you.

Iteration {iteration} of {max}. {remaining} calls remain.

Each turn, either call ONE tool that would most change your current
hypothesis, or conclude.

Your hypothesis must be one of:
  idiosyncratic  — specific to this asset
  market_wide    — the whole market moved
  regime_change  — a persistent shift in volatility level
  data_artifact  — a data quality problem, not a market event
  inconclusive   — the evidence does not support a call

INCONCLUSIVE IS A CORRECT ANSWER. Do not select a hypothesis you cannot
support from the evidence. Concluding "inconclusive" with three tool calls
is better than a confident wrong answer with six.

Do not cite any number that does not appear in EVIDENCE.

Return JSON: {"action": "call_tool"|"conclude", "tool": ..., "args": {...},
              "working_hypothesis": ..., "working_confidence": ...,
              "reasoning": ...}
working_confidence is one of low, medium, high. On "conclude", omit tool
and args.
```

**Filling it (T5.3).** `render_prompt` makes one pass over the `{name}`
placeholders, so the JSON braces stay literal and nothing substituted (a tool
summary, say) is read as a placeholder. `as_of` is `snapshot.as_of`; the LLM
needs it to choose dates, and the trigger's anomaly may be days earlier.
`{trigger}` is `format_trigger`: the escalation path, the anomaly (date,
metric, value, score, agreement), the forest score on path (b), and the
backtest summary, but not the backtest's breach dates (≈ 40 dates of
tokens; `check_breach_clustering` returns them on request). `{tools}` lists
each tool's LLM arguments and docstring summary (`TOOLS`). `{evidence}`
numbers each call with its args, error code if any, and `result_summary`.

The `inconclusive` instruction is load-bearing. Without it the model will
always produce a confident hypothesis, because that is what the schema seems
to want — the same forced-output-shape failure that made two-verdict DoC
produce performative dissent (§12.3). The fix is the same: give it a truthful
exit and then *measure whether it uses it*.

#### Safety bounds

| Bound | Value | Failure mode it prevents |
|---|---|---|
| `MAX_ITERATIONS` | 6 | Unbounded loop |
| `recursion_limit` | 25 | Backstop if iteration counting breaks |
| `MAX_INVESTIGATIONS` | 3 | Cost blowup on a bad day flagging 20 tickers |
| No-repeat rule | 2× same signature | Stuck loop re-calling one tool |
| Tool errors → evidence | always | One failing tool killing the run |
| Per-investigation timeout | 60s | Hung LLM call blocking the pipeline |

**Timeout (T5.3).** The `investigate` wrapper sets `deadline = clock() +
timeout_seconds` in the subgraph's input. `investigator_node` starts no LLM
call past it and ends with `error="timed out: ..."`. A call already in flight
can still overrun (the adapter's own HTTP timeout is 60 s per attempt), so
the wrapper also runs the subgraph in a daemon thread, streaming its state,
and stops waiting at the deadline. It then builds the result from the last
state it saw (`investigation_result`). Either way the result is
`terminated_by="error"` and keeps the evidence gathered so far. Like the
iteration cap, it also keeps the latest working hypothesis and confidence
(`timed_out`), with "timed out" in `reasoning`. On the free model in the
smoke runs (≈ 13–21 s per call), 60 s fits about 4 calls, so a timeout is the
usual ending there. Recording `inconclusive` would throw away a hypothesis the
model had held for several turns. The abandoned thread stops at its next
deadline check, and its result is discarded.

Hitting the iteration cap is a **normal outcome**, not an error: conclude from
whatever evidence exists, set `terminated_by="iteration_cap"`, and surface that
on the dashboard so a capped investigation is visibly distinct from a concluded
one.

#### Instrumentation

Append to `eval/investigator_log.jsonl` on every run: ticker, trigger,
full evidence chain, hypothesis, confidence, `n_iterations`, `terminated_by`,
and per-call `changed_hypothesis`. Tool-call efficiency, hypothesis
distribution, and inconclusive rate (§14.3) are all computed from this log.

As built (T5.3, `adapters/investigation_log.py`): the `investigate` wrapper
calls `log(payload, result, hypothesis_trace=..., elapsed_s=...)` once per
investigation, on every path (concluded, capped, timed out, failed). Real
runs pass `InvestigationLog()` as `build_graph(..., investigation_log=...)`.
Each line also has `as_of`, `priority`, `reasoning`, `model`,
`hypothesis_trace`, `elapsed_s` and `logged_at`. Values are plain JSON:
dataclasses become objects, dates ISO strings, NaN `null`. Writing never
raises. Prompts and responses aren't logged; per-call latency and tokens are
in `eval/llm_calls.jsonl` (§12.1).

`changed_hypothesis` is assigned retroactively by `label_efficiency`, not in
`tool_node`. When the tool runs, the LLM hasn't read its result, so there is
nothing yet to compare. Efficiency is computed over calls with a non-`None`
label. The final call before an iteration cap is never read, and counting it
as "didn't help" would bias the metric down on exactly the capped cases.
Turn it on with the first investigation — reconstructing it later means
re-running everything.


### 12.1 LLM adapter (`adapters/llm.py`): one client, a provider per use

Every LLM call goes through `LLMClient`. Three providers sit behind it:

| Provider | Transport | Key | Model variable | Used for |
|---|---|---|---|---|
| `openrouter` (default) | POST `https://openrouter.ai/api/v1/chat/completions` | `OPENROUTER_API_KEY` | `OPENROUTER_MODEL` | the hosted demo (free tier); the judge |
| `groq` | POST `https://api.groq.com/openai/v1/chat/completions` | `GROQ_API_KEY` | `GROQ_MODEL` | the hosted demo (free tier); the judge |
| `claude-cli` | the user's Claude Code CLI, `claude -p` | none: the CLI's own subscription login | `CLAUDE_CLI_MODEL` (blank = CLI default) | local testing and the eval (T7.2), **never hosted** |

The provider is chosen **per use** in `.env`, so the same code serves the
hosted demo, personal testing and the eval:

- **Pipeline** (investigator, writer, reviewer): `LLM_PROVIDER`, default
  `openrouter`. The model is the provider's model variable, else `llm.model`
  in config.
- **Judge** (T7.2, §14.2): `JUDGE_PROVIDER` and `JUDGE_MODEL`. Neither falls
  back to the pipeline's settings, so the judge is always a deliberate,
  separate choice. It should be a different model family from the pipeline
  (a free OpenRouter or Groq model when the pipeline runs on `claude-cli`).

Each setting is read from the environment first, then `.env`. Why the split:
the free tiers are too slow and too rate-limited for the eval (OpenRouter's
free daily cap stopped a run after 5 calls; Groq's free tier allows about 8K
tokens per minute, less than one ~14K-token writer call), and there is no
budget for paid tiers.

**Hosted rule: the hosted demo never uses the Claude login.** A Claude
subscription is for its owner's own use, so `claude-cli` must never sit behind
anything other people can reach. Any hosted deployment sets
`RISKPILOT_HOSTED=1`, which makes the client refuse `claude-cli` for every
role (the call fails before the CLI starts, with an error saying why), and
uses `openrouter` or `groq`. The host must not have the `claude` CLI
installed or logged in either. A hosted demo on free limits should show
stored results from earlier runs rather than let every visitor trigger fresh
LLM calls.

**HTTP providers (OpenRouter, Groq).** Same request for both:

```python
POST <provider url>
headers: {"Authorization": f"Bearer {<PROVIDER>_API_KEY}"}
body:    {"model": <configurable>, "messages": [...],
          "temperature": 0.2, "response_format": {"type": "json_object"}}
```
- Model string comes from `.env` or config, not hardcoded, so models are
  swapped without touching code.
- `temperature=0.2`: this is reporting, not creative writing.
- Groq's JSON mode rejects a request whose messages never mention "JSON";
  every RiskPilot prompt asks for a JSON object, so this holds.

**`claude-cli`.** One subprocess per attempt:

```
claude -p --output-format json --tools "" --strict-mcp-config
       --disable-slash-commands --safe-mode --no-session-persistence
       --system-prompt <JSON-only instruction> [--model $CLAUDE_CLI_MODEL]
```
- `--tools ""` turns off every built-in tool, `--strict-mcp-config` (with no
  `--mcp-config`) loads no MCP server, `--disable-slash-commands` no skills,
  and `--safe-mode` no user customizations (CLAUDE.md, hooks, plugins, custom
  agents). `--no-session-persistence` saves no transcript. A short system
  prompt replaces the coding-agent one: reply with exactly one JSON object.
- `--bare` is not used: it would skip the subscription login and accept only
  `ANTHROPIC_API_KEY`.
- The prompt goes on **stdin**, never in argv. A system message in a message
  list joins the system prompt; the rest is flattened into one user turn
  (every caller sends a single user message).
- Each attempt runs in a **fresh empty temporary directory**, removed
  afterwards, so no project CLAUDE.md or settings load.
- The child's environment drops every `ANTHROPIC_*` variable, so it can only
  use the subscription login and never bills an API key. It also drops the
  OpenRouter and Groq keys, and the `CLAUDE_CODE_*` / `CLAUDECODE` session
  variables of any Claude Code session it is launched from (so it never
  attaches to it). It keeps `CLAUDE_CODE_OAUTH_TOKEN`.
- The reply is the JSON result's `result`. `model` is the `modelUsage` entry
  with the most output tokens. Prompt tokens are `input_tokens` plus both
  cache counts; completion tokens are `output_tokens`.
- No temperature control: the CLI has no flag for it, so `claude-cli` runs at
  the model's default. Two runs on identical input vary more than at 0.2.
  The eval reports that and measures inter-run variance (§14.2).
- One attempt times out at 300 s wall clock (an HTTP timeout is per read,
  not total). The investigator's own 60 s deadline still applies (§12.0).

**Failure handling (all providers).**
- Retry with exponential backoff, max 3 attempts.
- On terminal failure: append to `state["errors"]` and return `None` — the
  pipeline continues and the dashboard shows numbers without commentary
  (graceful degradation, §7 of requirements).
- Never let an LLM exception propagate out of the node.

**Interface (T4.2, T4.4).** `LLMClient.from_config(cfg, role="pipeline")`
(or `role="judge"`) resolves the provider, model and key as above, takes
`llm.temperature` and `llm.max_retries` (read as the total number of
attempts: 3), and reads `RISKPILOT_HOSTED`. It never raises: a configuration
problem (no or unknown provider, a missing key, a missing model for an HTTP
provider, `claude-cli` when hosted) is in `client.problem`, and every call
fails with it before any request. `client.describe()` gives
`"provider (model)"` for printing, never the key. `client.call(prompt, *,
stage, errors)` takes one user-message string or a list of `{"role",
"content"}` messages. It returns an `LLMResponse`:

- `content`: the reply text.
- `parsed`: the text as a JSON object, with a Markdown fence stripped, or
  `None`.
- `model`: what the provider reports using.
- `prompt_tokens`, `completion_tokens`: `None` if the response has no usage.
- `latency_s` and `attempts`.

On terminal failure `call` returns `None` and appends one message to the
caller's `errors` list. The node then returns `{"errors": errors}`, since the
adapter never touches state. `call` never raises.

- *Retried, HTTP*: 429 and 5xx, timeouts and connection errors, a 200 whose
  body is an error with a 429/5xx code (or a non-numeric code), and a 200
  that isn't JSON or has no message content. The wait before attempt *k+1*
  is `1 s · 2^(k-1)`, or `Retry-After` if that is longer, capped at 20 s. One
  HTTP attempt times out at 60 s.
- *Retried, claude-cli*: a timeout, output that isn't the JSON result, an
  empty result, and a reported error that reads as transient (overloaded,
  5xx, rate limit, connection).
- *Not retried, HTTP*: any other 4xx (401 key, 402 credits, 400 a request the
  model rejects), and an error body with such a code. Repeating them cannot
  help.
- *Not retried, claude-cli*: the CLI missing from `PATH`, a non-zero exit with
  no JSON result (stderr goes in the error), and any other reported error,
  including the subscription's usage limit and a missing login: a retry
  would only spend usage.
- A configuration problem fails before any request.
- *Malformed JSON* in a successful response is not an adapter failure:
  `parsed` is `None` and the node decides (the reviewer retries once, §17).
- *The key* goes only in the `Authorization` header. It is never logged or put
  in an error message.

Tests fake both transports (`post=` and `run=`): `tests/test_llm.py` and
`tests/test_llm_providers.py`, whose shared guard fails any real HTTP request
or subprocess.

**Per-stage logging (§17.1).** Every call, successful or not, produces a
`CallRecord`: `stage`, `provider`, requested `model`, `ok`, `attempts`, `latency_s` (wall
clock including backoff), the token counts, `error`, and a timestamp. Records
go to the `riskpilot.llm` logger and to `client.records`. `from_config` also
appends them as JSON lines to `eval/llm_calls.jsonl` (gitignored).
`usage_by_stage(records)` sums them per stage for the eval. Prompts and
responses are not logged here; the investigator's own log (§12.0) records
its evidence.

### 12.2 Commentary Writer (`agents/commentary.py`)

Input to the prompt is **serialized JSON of the snapshot**, not prose. Ask for
JSON back so parsing is not a scraping exercise:

```json
{
  "portfolio_summary": "...",
  "per_asset": {"AAPL": "...", "MSFT": "..."}
}
```

Prompt skeleton (`prompts/commentary.txt`):
```
You are a risk analyst writing desk commentary for a portfolio review.

RULES
- Use ONLY numbers that appear in the DATA block below. Never estimate,
  round to a different figure, or introduce any number not present.
- If a value is absent, write that it is unavailable. Do not infer it.
- No investment advice, no buy/sell recommendations. Describe risk only.
- 2–4 sentences per asset. Plain desk English, no marketing tone.

DATA
{snapshot_json}
{backtest_json}
{anomalies_json}
ESCALATED: {escalated_tickers}

Return JSON only, matching this schema: {...}
```

**As built (T6.1).** `prompts/commentary.txt` extends the skeleton with the
rules the guardrail enforces (§10.5): nothing from outside DATA (no events,
news, policy, company names); EXPLANATORY language and hypothesis words only
for a ticker under `INVESTIGATED:`, and only for its own hypothesis;
RELATIONAL language elsewhere, with data on both sides; directions from the
sign of `change`; no arithmetic of the writer's own. Each investigated
ticker's section must state the hypothesis and confidence, say
"inconclusive" when it is, mark a finding provisional when `terminated_by`
isn't `concluded`, and quote at least one figure from the evidence.

**Tightened (2026-12-06).** Live run 1's draft kept to four sentences a
section but recited DATA: 12–23 figures per section, with little said
about what they meant (T6.1 finding (1)). The prompt now has a "HOW TO
WRITE: INTERPRET, DON'T LIST" block. The reader has the metrics table, so
each section picks three to five figures and says what they imply. For a
holding that is its risk level and direction, whether VaR has held up (the
backtest's status, breaches against expected), and anything unusual
(anomaly, fat tails, the investigation's finding). The portfolio summary
covers level, diversification, and findings the holdings share, stated
once. The prompt shows example interpretations with `<n>` placeholders,
not figures, so no example number can leak into a draft. It allows at most
two figures a sentence, asks for one or two evidence figures rather than
the whole chain, and lists the hypothesis words' near synonyms (specific
to, broad-based, structural, regime...) that check 4 reads as hypotheses,
so interpretive wording stays inside the guardrail. Limits:
`commentary.MAX_SENTENCES` = 4 and `MAX_FIGURES` = 6 per section, counted
with the guardrail's own readers (`guardrail.split_sentences`,
`guardrail.figures`: every number check 1 would read, minus dates, windows,
names and bare 95%/99% labels). Only the maxima are enforced. A one-sentence
section on a quiet holding is not worth a retry, so the prompt's "2–4"
lower bound is guidance only. These are prompt rules, not risk thresholds,
so they are constants beside the prompt rather than config.

*DATA* (`commentary.writer_data`) is one JSON object: `as_of`, `portfolio`
(VaRs, parametric VaR and divergence, volatility, diversification benefit,
mean and pairwise correlations, `change`) and `per_asset` (weight, VaRs,
vols, latest return, kurtosis, observations, `change`, the backtest,
anomalies, `escalated`). Anomalies are split at the escalation recency
cutoff (`recent_since`, §11.3, also in DATA): `recent_anomalies` (the last
`recency_window_days` trading days) and `earlier_anomalies` (older, dated
history), each the top `top_anomalies_per_asset` by rank. The prompt has the
writer lead a holding's section with a recent anomaly when there is one,
treat earlier ones as dated history, mention excess kurtosis only where it
stands out, and never quote DATA key names. Changed 2026-12-06, after eval
run `20261206T092808Z`: a single window-wide "most severe anomaly" list let
the writer quote a years-old anomaly on a calm day as if current, and lose
the day's move in a fixed volatility/backtest/kurtosis template (tasks T7.2,
analysis). Called without `recent_since`, `writer_data` keeps the single
`top_anomalies` list.

*Recent context* (`core/context.py`, added 2026-12-27 after eval run
`20261226T205833Z`). Per holding: `volatility_level` (the latest 20-day
volatility ranked against its own lookback: very low below the 10th
percentile, low below the 30th, typical below the 70th, high below the 90th,
else very high), `large_recent_fall` (date and return of the worst day in the
recency window, only if beyond the 99% VaR) and `breaches_bunched_recently`
(3 or more breaches in the last 20 days). For the portfolio:
`volatility_level`, and `market_last_week` / `market_last_month`, the
benchmark's direction in words (within ±1% is "roughly flat"). These bands
are wording rules, not risk thresholds, so they are constants. The fall is
the only new figure, and the guardrail takes it as a fact (`recent_falls`).
`recent_anomalies` leaves out a low-severity flag raised by one detector
only, which is too weak to report as news; escalation still sees it. The backtest entry includes
`expected_breach_rate` (5% at 95%), since a writer naturally quotes it. An investigated ticker
also has `investigation`: `hypothesis`, `confidence`, `terminated_by`, and
the evidence as each tool's `args` and `result` (its `result_values`; an
error call carries `error` and `message` instead).
**The Investigator's `reasoning` is never sent**, nor are the tools'
`result_summary` strings. The reasoning is the model's own prose and can
carry outside knowledge: both T5.3 live runs named COVID-19, which no tool
returned. Lists longer than 10 items (breach dates) keep the last 10.
Figures are written the way the commentary should quote them: fractions as
percentages to two decimals ("2.08%"; changes and returns signed), counts as
integers, correlations, ratios, scores and p-values to four significant
digits. All are within the guardrail's tolerance of the true values.

*Reply.* Usable means a JSON object with a non-empty `portfolio_summary`
and a non-empty `per_asset` string for every holding (other keys are
dropped, with a note in `errors`), and each investigated ticker's section
states its hypothesis as check 4 reads it (`guardrail.stated_hypotheses`), or
"inconclusive", and no section is over `MAX_SENTENCES` sentences or
`MAX_FIGURES` figures (`commentary.length_problems`). An unusable reply is
retried once, with its problems appended to the prompt. After that, a structurally valid draft is kept with
the problem in `errors` (the reviewer and guardrail still see it). Without
one the node returns `draft=None` and the run renders metrics without
commentary (§17). An adapter failure isn't retried again: the adapter
already retried it (§12.1). Citation of the evidence is check 4's job.

### 12.3 Reviewer — Disagree-or-Commit (`agents/reviewer.py`)

Receives the **same DATA block** plus the draft. Sharing the data is what makes
this a real check rather than a stylistic pass.

```
You are reviewing another analyst's draft risk commentary.

Return exactly one verdict:

DISAGREE — the draft contains a factual error, a number unsupported by
DATA, a causal claim (DATA contains no causal information), or omits a
materially important risk present in DATA. Name the specific problem and
supply corrected text for each affected section.

COMMIT — the draft is accurate, AND there is a substantive observation in
DATA it failed to mention. State that observation.

AFFIRM — the draft is accurate and complete. There is no substantive
addition to make.

Do not manufacture a disagreement or a trivial restatement in order to
avoid AFFIRM. AFFIRM is the correct answer for a good draft.

Return JSON: {"verdict": "...", "reasoning": "...",
              "revised_sections": {"<portfolio_summary | TICKER>": "..."},
              "added_observation": "..."}
```

**Why three verdicts** — the published DoC protocol forces disagree-or-commit,
which means every call must produce either dissent or a new observation
regardless of whether either is warranted. That manufactures performative
critique and padded restatements: sycophancy inverted. `affirm` gives the model
a truthful exit. The cost is that a lazy model may over-select it, which is
exactly why the rate is measured rather than assumed.

**Response validation** (prompt instructions don't guarantee compliance):
- `disagree` with empty `revised_sections`, or with a key that isn't
  `portfolio_summary` or a ticker in the draft → malformed, retry once.
- `commit` with empty `added_observation` → same.
- Second failure → record `affirm` with an `inconclusive` note; let the
  guardrail carry the weight.

**Final text selection:** `disagree` → each section in `revised_sections`
replaces that section of the draft, the rest render unchanged, and the
objection is shown alongside; `commit` → draft renders with
`added_observation` appended; `affirm` → draft renders unchanged. Verdict and
reasoning are always displayed. A single `revised_text` string can't do
this: the draft is structured (`portfolio_summary` + `per_asset`), and one
flat string can't say which section it replaces.

**The guardrail checks the final text**, the version that will render after
the reviewer's revisions or addition, not the writer's draft. Reviewer text is
LLM output like any other and gets no exemption.

**Instrumentation (required, feeds §14):** every run appends to
`eval/reviewer_log.jsonl` — verdict, reasoning, whether the guardrail passed,
and a hash of the draft. This is what makes the base-rate and correlation
analysis possible after the fact. Without logging from day one you will have to
re-run everything to produce the numbers.

**As built (T6.3).**
- *Prompt* (`prompts/reviewer.txt`): the text above, plus the rules the draft
  had to follow. A causal claim is allowed for an INVESTIGATED ticker
  stating its own hypothesis, which is why the INVESTIGATED line is there.
  It receives the writer's DATA block (`commentary.writer_data`, same
  formats, no Investigator reasoning) and the draft shown flat, section name
  → text (`portfolio_summary`, then each holding). That way the
  `revised_sections` keys are exactly those names.
- *Validation* (`reviewer.parse_verdict`): as listed above. Also malformed:
  a verdict other than the three, and a revised section with empty text.
  Fields a verdict doesn't use are dropped. The retry appends the problems
  to the prompt. The second failure gives `affirm` with
  `inconclusive=True` and the problems in `reasoning` and `errors`. A failed
  call (the adapter already retried) is not retried again: `review` is
  `None` and the draft renders unchanged.
- *Final text* (`reviewer.final_sections`): a `commit` observation becomes its
  own `added_observation` section after the draft's, so it is checked and
  rendered as the reviewer's, not merged into a writer section.
- *Nodes.* `review_commentary` writes `review`. `guardrail_check` writes
  `final_commentary` and `guardrail`, the report on the final text. With no
  draft both are no-ops.
- *Log* (`adapters/review_log.py`). One line per review, written by
  `guardrail_check`. It carries `as_of`, `source` (`"graph"`, or `"planted"`
  from the harness), the verdict, `inconclusive`, reasoning, revised
  sections, observation, model, `draft_hash` (SHA-256 of the sections), and
  two guardrail summaries:
  - `draft_guardrail`, on the writer's draft. The reviewer can't change it,
    so it is the independent signal the reviewer/guardrail correlation
    (§14.3) needs.
  - `final_guardrail`, on the text that renders.

**Planted-error harness (`eval/planted_errors.py`, T6.3).** It starts from a
real draft that passes the guardrail: the latest live draft for the date in
`eval/commentary_smoke.jsonl`. Each case plants one error in one section,
using that date's DATA:
- fabricated VaR;
- fabricated breach count;
- another holding's VaR;
- "rose" → "fell";
- an outside cause (the Fed);
- "driven by" for an uninvestigated ticker;
- a swapped hypothesis;
- a fabricated evidence figure;
- a wrong backtest status;
- a deleted finding.

The kinds start at different holdings, so the plants spread over the
sections. Clean copies are reviewed as controls. *Caught* means a
`disagree` that revises the planted section (for the deleted finding, a
`commit` naming the ticker also counts). *Fixed* means the planted text is
gone from the revision. A `disagree` on a control is a false alarm. The
guardrail runs on every planted draft as the oracle: it must flag the first
eight kinds and miss the last two, which test the reviewer beyond the
guardrail. A dry run, the default, makes no call. `--live` makes one
reviewer call per case and logs each with `source="planted"`. A case whose
call fails is *not reviewed*. It is left out of every rate and listed
apart, never counted as a miss or as a clean control. The run stops at the
first failed call, since a daily limit or an outage fails the rest too, and
prints the `--kinds`/`--controls` command that resumes the remaining cases.

## 13. Dashboard (`app/dashboard.py`)

```
┌──────────────────────────────────────────────────────────┐
│ Sidebar: portfolio select · lookback · confidence · Run  │
├──────────────────────────────────────────────────────────┤
│ Row 1 — Metric cards                                     │
│   Portfolio VaR 95% │ Portfolio vol │ Div. benefit │ #Anom│
├──────────────────────────────────────────────────────────┤
│ Row 2 — Left: per-asset risk table (VaR/vol, ⚠ on        │
│           escalated rows)                                 │
│         Right: correlation heatmap                        │
├──────────────────────────────────────────────────────────┤
│ Row 3 — Backtest panel                                    │
│   per ticker: breaches vs expected, p-value, ✓/⚠ calib.  │
│   price chart with VaR line and breach days marked        │
├──────────────────────────────────────────────────────────┤
│ Row 4 — Investigation panel (escalated tickers only)      │
│   hypothesis badge + confidence                           │
│   "6 iterations · concluded"  or  "6 · capped"            │
│   expander "Evidence chain" → ordered tool calls:         │
│     1. compare_to_benchmark(SPY)  → benchmark vol flat    │
│     2. check_peer_correlation(20) → 0.72 → 0.31           │
│     3. check_volume_profile()     → 3.4× 20d average      │
│   ← this panel is the demo. It makes the agent's          │
│     reasoning inspectable instead of asking for trust.    │
├──────────────────────────────────────────────────────────┤
│ Row 5 — Commentary                                        │
│   badges:  [✓ verified | ⚠ N unverified claims]           │
│            [✓ committed | ✓ affirmed | ⚠ disagreement]    │
│            [↻ corrected after N retries]  (if fired)      │
│   portfolio summary, then per-asset expanders             │
│   expander "Reviewer notes" → verdict + reasoning         │
│   expander "Guardrail detail" → claim table, unverified   │
│            values highlighted                             │
└──────────────────────────────────────────────────────────┘
```

Implementation notes:
- `@st.cache_data(ttl=3600)` on the price fetch only. Never cache the LLM
  nodes — a cached "commit" verdict is a lie about a fresh draft.
- Run the graph in a `st.spinner`; render from the returned final state.
  Since T3.3, Run calls `graph.build.run(cfg, as_of, fetch=dashboard_fetch)`
  (before that it called the stages directly; the renderers didn't change).
  `dashboard_fetch` serves the Streamlit-cached panel. For the router's
  single refetch (`refresh=True`) it bypasses both caches and clears the
  Streamlit one, so the next Run doesn't get back the panel that triggered
  the refetch. Backtest, anomalies and escalations are in the stored state
  but not rendered yet (T7.1). Row 1's cards so far: historical VaR 95% and 99%, var-cov
  VaR 95% with `vcv_divergence`, portfolio vol and diversification benefit
  (#Anom arrives with T2.5). A negative historical benefit shows a warning
  on the page (§10.2). Row 2's correlation heatmap is a formatted table for
  now. The last result is kept in
  `st.session_state`, so later widget changes redraw it without rerunning.
- The sidebar also has a point-in-time toggle and date (`as_of`, §16). The
  lookback input overrides `portfolio.lookback_days` for that run only. The
  confidence selector picks which `AssetRisk` VaR columns are shown, from the
  levels the model has fields for (95%, 99%).
- The fetch's cache key includes the last completed US session (§10.0), so a
  panel cached before the close isn't served after it.
- Streamlit reruns top-to-bottom on every widget interaction, so the graph
  invocation must sit behind an explicit **Run** button, not execute on import.
- The dashboard reads state and renders. If you find yourself computing a risk
  number inside `dashboard.py`, it belongs in `core/`.

**As built (T7.1).**

*Two modes.* **Local** (default): Run uses the provider `.env` configures
(`LLMClient.from_config`; claude-cli for the owner), under the whole-run
budget from config (`investigator.whole_run_budget_seconds`). A provider
problem means no client: the run is metrics-only and the commentary panel
names the problem. **Hosted** (`RISKPILOT_HOSTED=1`, read by
`llm.is_hosted()`): no LLM client is built and no LLM call is made. The
metrics are computed live; the investigation and commentary panels show the
most recent **stored run** (`adapters/run_store.py`), with a banner naming
its `as_of`, when it ran, and its provider and model, and saying the demo
makes no LLM calls. `run_store.latest(as_of)` prefers the newest run for the
requested date, else the newest of any date, in which case a warning says
the text describes another date's figures. A local run is stored
(`runs/<as_of>_<run_at>.json`) when its commentary was checked (`storable`:
`final_commentary` and `guardrail` present), never on a timeout. `runs/` is
committed, not ignored: the hosted deployment can only read what is in git,
so the owner commits the run to show. A stored run keeps the escalated
tickers, investigations (evidence and reasoning), draft, review, final text,
guardrail report, correction count, budget and correction notices, errors,
timeline and usage.

*Streaming.* Run starts the graph in a background thread
(`graph/stream.py`: `start_run` → `RunHandle.events`, `stream_mode=["updates",
"values"]`). The script thread reads the events and draws each section once
as its data arrives: data status, portfolio cards, the backtest table, each
finished investigation. No widgets or charts are drawn mid-run, since a
second draw would duplicate their IDs. An `st.status` box shows per-stage
progress: each finished node with its time, "Investigating NVDA: 3 of 6
tools called, working hypothesis …" from the `investigate` wrapper's
progress callback (`nodes.Progress`), then the writer, any correction round
and the reviewer. When the run ends, the result (state, timeline, usage,
mode, stored-run path) goes to `st.session_state` and the page reruns to
draw the full panels. The page stops waiting at `run_deadline` plus a 2 s
grace for the deterministic guardrail, but never before the deterministic
half is done (`RunHandle.deterministic_done`): the metrics always render.
Past that point it renders metrics only with a timeout notice; the
background thread starts no further LLM stage (§17.1) and ends.

*Panels.* Row 1 adds the anomaly card (merged anomalies, with the escalated
count). Row 2's per-asset table has a `Flag` column (⚠ escalated). The
correlation heatmap is an Altair diverging blue–gray–red scale on a fixed
−1…+1 domain with the value in each cell; the table stays in a "Table view"
expander. Row 3 is a table with Breaches and Expected first, then test days,
the Kupiec p-value marked "(low power)" when `low_power_warning`,
independence, and the three-state badge (✓ calibrated / ⚠ miscalibrated /
? inconclusive). Below it, a chart of one holding's daily returns over the
test window with its breach days marked (a selectbox picks the holding). The
VaR line itself is not drawn: the rolling VaR series isn't in state, and
computing it in the app would break the rule above. Row 4 has one card per
investigation: hypothesis badge, confidence, "N tools · concluded / capped /
stopped", an "Evidence chain" expander (the ordered calls with args and
result summary, errors shown, and which call changed the hypothesis) and an
"Investigator reasoning" expander, which says the writer never sees it.
Escalated tickers without an investigation are listed. Row 5 has the badges
(guardrail ✓ verified (N claims) / ⚠ N unverified; reviewer ✓ affirmed /
✓ committed / ⚠ disagreement / ⚠ review inconclusive; ↻ corrected after N
retries), any budget or correction notice, the portfolio summary, per-holding
expanders, the reviewer's added observation, "Reviewer notes" and "Guardrail
detail" (the claim table, failures first). A "Run details" expander gives
the mode, the LLM, total time against the budget, the per-node timeline and
per-stage usage.

## 14. Eval harness (`eval/run_eval.py`)

### 14.1 Case selection — stratified, partly random

Hand-picking every case builds a set that flatters known strengths. The set is
therefore built by a documented rule (`eval/README.md`), ~18 cases across four
strata:

| Stratum | n | Selection |
|---|---|---|
| High-volatility windows | 5 | Chosen (Mar 2020, Feb 2018, Oct 2022, …) |
| Calm windows | 4 | Chosen — negative cases; correct output is boring |
| VaR-breach clusters | 4 | Chosen from backtest output |
| **Random dates** | **5** | **`random.Random(42).sample()` over full history** |

The random stratum is mandatory and non-negotiable. It is the only part of the
set not chosen by the author, and the per-stratum breakdown must be reported
alongside the headline number — a score carried entirely by the chosen strata
should be visible as such.

**Expected summaries are written before running the system.** Writing them
afterward converts the eval into a description of what the system already does.

Each case's `as_of` is passed into the run as `state["as_of"]`, so the
snapshot, backtest, anomaly scan, and escalation recency window all end on
that date, and no later data is visible.

```yaml
- id: covid_crash_2020
  stratum: high_vol
  weights: {AAPL: 0.5, JPM: 0.5}
  as_of: 2020-03-20
  lookback_days: 504
  expected: >
    Sharp volatility spike, at least one high-severity anomaly, VaR
    breaches well above expected.

- id: quiet_period_2017
  stratum: calm
  weights: {AAPL: 0.5, JPM: 0.5}
  as_of: 2017-08-15
  expected: >
    Low volatility, few or no anomalies, well-calibrated VaR. Must NOT
    manufacture alarm or describe routine variation as notable.

- id: random_seed42_03
  stratum: random
  weights: {AAPL: 0.5, JPM: 0.5}
  as_of: 2019-06-11
  expected: >
    [written before first run]
```

**Each case is a valid portfolio config.** A case sets `weights` (the
tickers are its keys) and `as_of`; benchmark, sector ETFs, and `peer_map`
come from `thresholds.yaml`, and the merged config goes through the same
load-time validation as a live run (§16). That rules out holding the
benchmark: an earlier draft used `tickers: [SPY, AAPL]` with no weights,
which fails three of the four checks. It held the benchmark, SPY had no
`peer_map` entry, and there were no weights to sum. `compare_to_benchmark`
would also have compared SPY against itself.

**As built (T7.2, cases drafted 2026-12-06).** The rule is `eval/README.md`,
written and committed before any case. Every case holds the house portfolio
(`config/portfolio.yaml` weights, `lookback_days: 504`), so only the date
varies. Strata:
- `high_vol`: 2018-02-08, NVDA 2018-11-16, 2020-03-20, NVDA 2023-05-25,
  2025-04-04. Oct 2022 from the table above was dropped for the second
  single-stock case, to balance the known answers.
- `calm`: 2014-06-27, 2017-11-03, 2019-12-27, 2023-12-15.
- `breach_cluster`: chosen by `eval/select_breach_clusters.py`. A day's
  score is the most breaches any holding had in the last 20 trading days
  (out-of-sample 95% VaR over the cached history). Days within 126 business
  days of a chosen case are excluded; picks are greedy and 126 days apart.
  Result: 2015-09-01, 2022-05-12, 2024-08-07, 2026-11-24.
- `random`: `random.Random(42).sample` over `pd.bdate_range("2012-09-04",
  "2026-11-30")`, giving 2022-09-19, 2014-06-04, 2013-01-24, 2024-04-25,
  2016-12-28.

Each case adds `expected` (what a correct commentary contains, in the data's
terms: no figures and no outside events, which the guardrail forbids the
commentary to name), `context` (the real-world cause; the judge never sees
it), `expected_status` (`draft` until the owner reviews; no eval run with a
draft) and, where the cause is public, `known_answer` (tickers or
`any_escalated`, hypothesis, basis). There are 8 known answers: the 5
`high_vol` cases, plus 2015-09-01, 2022-09-19 (market-wide) and AAPL
2013-01-24 (idiosyncratic), proposed while drafting and accepted by the
owner. 2026-11-24 is after the drafter's knowledge; the owner writes its
`expected`.

*The harness (`eval/run_eval.py`, built 2026-12-06).* The protocol is
pre-registered in `eval/README.md` "Running the eval". The default is a dry
run: the deterministic half of every case, aggregates only (the per-case
table, `--show-cases`, is kept out of the expected-summary review), the
router split with a threshold sweep, call counts and judge prompt size.
`--live` refuses drafts, and requires `claude-cli` with `CLAUDE_CLI_MODEL`
for the pipeline and a non-claude judge. It runs every case through
`build.run` with per-case logs under `eval/runs/<run_id>/logs/`, then
(`--ablation`) every escalated case with `build_graph(...,
investigate=False)`, which keeps the writer, reviewer, guardrail and
correction cycle but skips the investigator. It writes the blind
hand-scoring sheet before any judging, then judges each final text 3 times.
Each judge call is capped (prompt estimate + `max_completion_tokens` 1,200
≤ 4,000, with `reasoning_effort: low` through `LLMClient.extra_body`) and
paced under 6,000 tokens per rolling minute. Any failed call stops the run
with a `--resume` command; a resume refuses changed cases, providers or
models. `eval/eval_metrics.py` computes every §14.3 metric from the
transcripts, per-case logs and judge records; `--report RUN_ID` rebuilds
`eval/results_<run_id>.json` after hand-scoring. Dry run, 2026-12-06: 11 of
18 cases escalate (21 tickers: 19 by path (a), 1 by (b), 1 by (c)).

*Hypothesis-accuracy scoring* is pre-registered in `eval/README.md`
("Scoring rules"), set by the owner on 2026-12-06 before any run:
- Only known items escalated by path (a) `anomaly_high` or (b)
  `iforest_extreme` are scored. Path (c) `backtest_failure` items and missed
  escalations are reported separately, outside every accuracy figure.
- Each scored item is correct, wrong or inconclusive. A failed
  investigation is inconclusive, with its `terminated_by` reported.
  `regime_change` on a market-wide day is wrong.
- The headline is the strict `correct / scored`, with all three counts.
  Market-wide and idiosyncratic items are also reported separately.
- An optional, secondary lenient count gives 0.5 for `regime_change` on a
  market-wide item. It is never the headline.

### 14.2 Judge protocol and reliability

Binary rubric, as in the paper: 1 if the output contains the expected
information without contradicting it, else 0. Each case judged 3× (LLM scoring
is stochastic); report the mean.

**Who runs what (§12.1).** The pipeline under test runs on `claude-cli` (the
user's Claude subscription, `LLM_PROVIDER=claude-cli`). The judge is
`LLMClient.from_config(cfg, role="judge")`: `JUDGE_PROVIDER` and
`JUDGE_MODEL`, a free OpenRouter or Groq model, so judge and pipeline are
different model families. Every results file records both providers and
models. Eval results describe the Claude configuration, not the free model
the hosted demo runs, and the report says so.

**Reliability checks — an unvalidated judge score is a vibe:**
- **Judge-human agreement**: hand-score ≥5 cases yourself, blind to the judge's
  verdict, and report agreement. The judge is a different model family from
  the system under test, but still an LLM, and a weaker free model judging a
  stronger one; this bounds how much the headline number can be trusted.
- **Inter-run variance**: if the judge flips its own verdict across the 3 runs
  on identical output, the rubric is too vague — tighten it before quoting any
  score.

### 14.3 Reported output

```
eval/results_<timestamp>.json
├─ headline:        14/18 (0.78)
├─ by_stratum:      {high_vol: 5/5, calm: 2/4, breach: 4/4, random: 3/5}
├─ judge_human_agreement:  5/5 on hand-scored subset
├─ judge_inter_run_variance: 0.06
├─ reviewer_base_rates:  {disagree: 0.22, commit: 0.45, affirm: 0.33}
├─ reviewer_planted_error_catch_rate: 7/10
├─ reviewer_guardrail_correlation: φ = 0.31
├─ commit_observation_audit: 6/10 substantive, 4/10 restatement
├─ guardrail_failure_rate: 0.11
├─ investigator:
│    ├─ tool_call_efficiency: 0.58        # calls that moved the hypothesis
│    ├─ hypothesis_distribution: {idiosyncratic: .33, market_wide: .22,
│    │                            regime_change: .11, data_artifact: .06,
│    │                            inconclusive: .28}
│    ├─ mean_iterations: 4.2
│    ├─ terminated_by_cap_rate: 0.17
│    └─ hypothesis_accuracy_known_cases: 6/8   # strict; + counts, by-answer
│                                              # split, lenient (eval/README.md)
└─ ablation_investigator_off: 11/18 (vs 14/18 on)
```

**The two numbers that matter most in the investigator block:**
`inconclusive` rate and `hypothesis_accuracy`. An inconclusive rate near zero
means the agent is manufacturing certainty — structurally the same failure as a
reviewer that never affirms. And `hypothesis_accuracy_known_cases` is the only
direct evidence the loop does anything useful; on cases with a known answer
(March 2020 *is* market-wide, a single-stock earnings gap *is* idiosyncratic),
either it gets them right or it doesn't.

**The ablation is the honest test.** Score a subset with the Investigator
disabled. If commentary quality doesn't improve with it on, report that. A
measured negative result about your most complex component is a better
interview conversation than an unmeasured assumption that it helps.

Keep every transcript, especially the failures. Talking through a case the
system got wrong and why is worth more in an interview than the score. Note the
illustrative numbers above are a template, not a target — if the reviewer's
catch rate comes out at 2/10 and its verdicts correlate with nothing, report
that. A negative result honestly measured is a stronger artifact than a
flattering one.

## 15. Testing plan

| Test | Assertion |
|---|---|
| `test_var_known_series` | VaR of a hand-built series equals the manually computed percentile |
| `test_var_sign` | VaR is positive for a loss-bearing series (catches sign-flip bugs) |
| `test_snapshot_change_matches_recompute` | `AssetRisk.change["vol_20d"]` equals vol_20d at `as_of` minus vol_20d recomputed at `as_of` − `direction_lag_days` |
| `test_portfolio_var_diversification` | Portfolio VaR < weighted sum of asset VaRs when ρ < 1 |
| `test_portfolio_var_perfect_correlation` | With ρ = 1, portfolio VaR ≈ weighted sum |
| `test_vcv_diversification_nonnegative` | Parametric diversification benefit ≥ 0 on correctly aligned data; a hand-built 2-asset case (σ 1% vs 4%, weights 0.9/0.1, ρ 0.5) with Σ's columns swapped trips the assertion |
| `test_portfolio_var_method_consistency` | Historical portfolio VaR on normal synthetic data ≈ var-cov figure (they should only diverge on fat tails) |
| `test_kupiec_well_calibrated` | Synthetic 5% breach rate → `"calibrated"` |
| `test_kupiec_miscalibrated` | Synthetic 20% breach rate → `"miscalibrated"` |
| `test_kupiec_low_sample_inconclusive` | n_breaches < 5 → `"inconclusive"`, not a pass or fail |
| `test_kupiec_zero_breaches` | No divide-by-zero / log-of-zero crash; status `"inconclusive"` |
| `test_kupiec_all_breaches_miscalibrated` | Every test day breached → finite LR, status `"miscalibrated"` |
| `test_christoffersen_no_transitions` | Zero or all breaches → `LR_ind = 0`, `independent=True`, note set, no crash |
| `test_christoffersen_detects_clustering` | Breaches forced into one run → `independent=False` while Kupiec still passes (proves the tests are complementary) |
| `test_backtest_no_lookahead` | VaR at index t unchanged when data after t is altered |
| `test_backtest_test_period_spans_lookback` | With warm-up history present, `n_days == lookback_days` |
| `test_zscore_flags_spike` | Injected 5σ spike is flagged |
| `test_iforest_deterministic` | Same input twice → identical flags |
| `test_agreement_promotes_severity` | Same date flagged by both → `agreement="both"`, severity raised |
| `test_agreement_clamps_iforest_only` | iforest-only flag stays `severity="low"` |
| `test_guardrail_catches_fabrication` | Invented number → `unverified_number` |
| `test_guardrail_catches_fabricated_breach_count` | "41 breaches" when `n_breaches` = 27 → `unverified_number`; "27 breaches" → verified; the "20" in "20-day volatility" is not checked as a claim |
| `test_guardrail_tolerates_rounding` | "42%" against 0.4213 → verified |
| `test_guardrail_tolerance_small_magnitude` | "2.1%" against VaR 0.0208 → verified; "2.9%" → rejected. Pins hybrid tolerance at small values, where relative-only and absolute-only diverge sharply |
| `test_guardrail_allows_snapshot_relational` | "div. benefit fell as correlations rose" with no investigation → verified (Category A) |
| `test_budget_cuts_the_correction_round` | With a fake clock: writer and reviewer fit the 180 s budget, the correction round would start past it, so the run ends on the checked text, flagged, with `budget_exhausted` |
| `test_budget_stops_before_the_reviewer` | A writer that ran past the budget: no review, no guardrail, no final text |
| `test_budget_spent_before_investigations` | Budget 0: no investigator or writer call; each escalated ticker gets a stopped result naming the run budget |
| `test_page_stops_waiting_at_the_budget` | A call hung past `until`: the stream reader stops with the metrics in its view, never before the deterministic half is done |
| `test_local_run_investigates_writes_and_stores` | Dashboard, scripted LLM: investigation card and evidence chain, commentary badges, timeline, and the run saved to `runs/` |
| `test_hosted_mode_shows_the_stored_run_and_calls_no_llm` | Hosted: no LLM client is built; live metrics; the same-date stored run's investigations and commentary, with provider and model named |
| `test_spent_budget_renders_metrics_only` | Dashboard with the budget spent: no writer call, metrics render, timeout notice, nothing stored |
| `test_writer_gets_findings_not_reasoning` | An investigated ticker's DATA entry has hypothesis, confidence, terminated_by and evidence only; the live run's COVID-19 reasoning appears nowhere in the writer prompt |
| `test_interpreted_draft_passes_the_guardrail` | A draft in the tightened prompt's style (2–4 sentences, ≤ 6 figures a section, interpretation in relational words, causal words only for the investigated ticker) is accepted in one call and passes the guardrail with every figure verified |
| `test_writer_limits_section_length` | A section over 4 sentences, or live run 1's 16-figure AAPL section, is retried once with the problem named per section; a second over-long reply is kept and flagged in `errors` |
| `test_data_figures_pass_the_guardrail` | Every DATA figure quoted as written verifies against the guardrail (formats are within tolerance) |
| `test_escalated_ticker_must_state_its_hypothesis` | A section that omits or contradicts its investigation's hypothesis is retried once, then kept and flagged in `errors` |
| `test_writer_runs_once_after_all_investigations` | With 3 parallel investigations the writer runs once, last, and sees all three |
| `test_malformed_reply_retried_once` | Each malformed shape (bad verdict, disagree without or with unknown `revised_sections` keys, commit without observation, non-JSON) is retried once with its problem named; a second failure → `affirm` + `inconclusive` |
| `test_guardrail_checks_the_final_text` | A reviewer revision that fabricates a figure, or an observation with an outside cause, fails the guardrail though the draft passed; a reviewer fix of a bad draft passes |
| `test_reviewer_log` | One `reviewer_log.jsonl` line per review, with `draft_hash` and the guardrail on both draft and final text |
| `test_every_kind_plants_one_error` | Each planted kind changes one section, and the guardrail flags exactly the kinds marked visible |
| `test_guardrail_portfolio_paragraph_can_pass` | A full portfolio-level paragraph with relational language passes with zero investigations — regression guard against the structural always-fail defect |
| **Escalation** | |
| `test_escalation_iforest_extreme_path` | An `iforest_only` record at the 0.3rd percentile escalates despite `severity="low"` |
| `test_escalation_iforest_routine_does_not` | An `iforest_only` record at the 1.5th percentile does not escalate |
| `test_escalation_iforest_extreme_both_record` | A `both`/`medium` record (|z| 3.2) whose day has an extreme isolation score escalates by path (b), judged by the forest score; the same record on a routine forest day does not |
| `test_escalation_anomaly_alone_suffices` | High-severity anomaly with a clean backtest still escalates (at `medium`) — the AND-gate regression test |
| `test_escalation_backtest_alone_suffices` | Miscalibrated + 1.6× breaches with no anomaly escalates at `low` |
| `test_escalation_priority_ordering` | Corroborated anomaly outranks uncorroborated, which outranks backtest-only |
| `test_escalation_respects_max` | 5 eligible tickers → exactly 3 dispatched, highest priority first |
| `test_escalation_ignores_old_anomalies` | A high-severity anomaly older than `recency_window_days` does not escalate; the same record inside the window does |
| `test_guardrail_catches_misattribution` | NVDA's real VaR attributed to MSFT → `wrong_asset` |
| `test_guardrail_catches_reversed_direction` | "volatility rose" when it fell → `wrong_direction` |
| `test_guardrail_catches_external_causal` | "due to the Fed decision" → `unsupported_causal`; so is "driven by the COVID-19 crash" even when the hypothesis matches the investigation and the evidence is cited, and in relational or marker-free sentences |
| `test_guardrail_allows_investigated_causal` | Claim matching hypothesis + citing evidence chain → verified |
| `test_guardrail_catches_contradicting_causal` | "sector-wide selling" on an `idiosyncratic` verdict → `unsupported_causal` |
| `test_guardrail_catches_uncited_evidence` | Figure attributed to investigation but absent from every `result_values` → `uncited_evidence` |
| **Investigator** | |
| `test_each_tool_returns_toolcall` | All 8 tools return a well-formed `ToolCall` on valid input |
| `test_tool_error_does_not_raise` | Tool given bad input returns error in `result_values`, doesn't throw |
| `test_investigator_respects_iteration_cap` | Mocked always-call-tool LLM → terminates at 6 with `terminated_by="iteration_cap"` |
| `test_investigator_no_repeat_calls` | Same tool+args 3× → third returns the repeat note, tool not re-executed |
| `test_investigator_terminates_on_conclude` | Mocked conclude response → subgraph reaches END |
| `test_send_fanout_count` | 3 escalated tickers → 3 `Send` dispatches, 3 results merged |
| `test_investigations_reducer_merges` | Parallel results accumulate, none overwritten |
| `test_parallel_investigations_no_update_conflict` | 3 concurrent `Send` branches finish without `InvalidUpdateError`; the parent receives writes only to `investigations` |
| `test_escalated_tickers_populated` | After `select_escalations`, `state["escalated_tickers"]` matches the tickers the router dispatches |
| `test_evidence_chain_ordering` | Evidence log preserves call order under the reducer |
| `test_changed_hypothesis_labels` | Scripted mock whose hypothesis changes only after call 2 → call 2 labelled `True`, others `False`; final call before the cap labelled `None` |
| `test_self_correction_max_retries` | Guardrail failing differently every round → exactly 2 retries, then renders flagged |
| `test_repeated_failures_end_the_cycle` | The same failure after a correction round → no second round, renders flagged |
| `test_failure_only_in_the_observation_gets_one_round` | The 2020-03-16 "This came…" sentence, in the reviewer's observation every time → one round carrying the reviewer's point, then renders flagged |
| `test_the_observation_only_round_can_pass` | The same, with the reviewer affirming the second draft → one round, passes |
| `test_bare_number_is_not_a_percentage_of_a_plain_field` | "0.92" against a 0.0092 p-value, and likewise for a correlation, kurtosis and z-score, is rejected (T6.5) |
| `test_inherited_metric_does_not_widen` | A figure under a borrowed metric must match that metric, not another field of the ticker (T6.5) |
| `test_stored_runs`, `test_planted_error_base_draft` | The stored live runs and the planted-error base draft read as before (`tests/fixtures/live_drafts.json`) (T6.5) |
| `test_evidence_figure_near_a_snapshot_value_is_still_cited` | The 2020-03-16 NVDA section: "78.30%" and "0.9206" are matched to the tool results, so the section passes |
| `test_snapshot_figures_do_not_count_as_citations` | A snapshot figure near, or equal to, a tool result but not quoted as the investigation's finding cites nothing |
| `test_failed_correction_keeps_the_flagged_text` | A correction round whose writer call fails ends the run on the last checked text, flagged |
| `test_feedback_names_each_failed_claim` | Each failed claim goes back with its section, sentence and reason; the reviewer's observation doesn't |
| `test_router_low_sample` | n < 250 → `"zscore"` |
| `test_router_near_normal_zscore` | n ≥ 250, kurtosis below `fat_tail_kurtosis`, nothing miscalibrated → `"zscore"` |
| `test_router_miscalibrated` | Any `"miscalibrated"` ticker → `"both"` |
| `test_router_ignores_inconclusive` | `"inconclusive"` alone does **not** force `"both"` |
| `test_escalation_pvalue_alone_does_not` | `"miscalibrated"` status with breaches ≤ 1.5× expected and no recent anomaly → not escalated (a Kupiec p-value alone is never a trigger) |
| `test_cache_invalidates_when_stale` | Cache older than TTL is not served |
| `test_as_of_truncates_future_rows` | With a past `as_of`, no row in `MarketPanel` is dated after it |
| `test_historical_run_not_flagged_stale` | A run with `as_of` = 2020-03-20 and data through that date routes `"proceed"`, not `"refetch"` |
| **Universe / wiring** | |
| `test_universe_includes_context_tickers` | Fetch covers benchmark + sector ETFs + all peer_map values |
| `test_context_ticker_excluded_from_portfolio_math` | Portfolio VaR and covariance use portfolio tickers only |
| `test_context_ticker_cannot_escalate` | A context ticker with an extreme move is never escalated |
| `test_missing_context_ticker_does_not_fail_run` | Peer fetch failure → tool returns error into evidence, run completes |
| `test_missing_portfolio_ticker_aborts_run` | Holding still absent after the refetch → router returns `"abort"`, error names it, `compute_risk` never runs, weights never renormalized |
| `test_panel_carries_volume` | `MarketPanel.volume` is populated and reaches `InvestigationState` |
| `test_all_tools_runnable_from_send_payload` | Every one of the 8 tools executes against the exact dict `escalation_router` dispatches — the regression guard for the three tools that were unreachable |
| `test_peer_map_completeness_validated` | A portfolio ticker missing from `peer_map` fails at load |
| `test_benchmark_as_holding_fails` | A config holding the benchmark ticker fails at load |
| `test_weights_must_sum_to_one` | Weights summing to 0.90 fail at load; weights are never renormalized |
| `test_benchmark_must_resolve` | A benchmark the probe can't fetch fails at load |
| `test_broken_config_reports_every_error` | Weights = 0.90 plus MSFT missing from `peer_map` raises one error naming both, without probing the network |
| `test_peer_that_is_holding_stays_portfolio_tier` | With the example config, AAPL and MSFT are portfolio-tier only, context tier excludes them, and `universe` has no duplicates |
| `test_full_run_produces_every_metric` | `run_eval.py --live --ablation` with fake pipeline and judge clients: every §14.3 key in the results, 3 judge verdicts per case per pass, judge calls paced under the per-minute token budget, `context` never in a judge prompt, the strict and lenient known-answer counts, a blank blind hand-scoring sheet |
| `test_resume_after_a_failed_judge_call` / `_pipeline_call` | A failed call stops the run with a resume command; the resume reruns nothing already done, and a failed case reruns from clean logs |
| `test_ablation_graph_skips_only_the_investigator` | `investigate=False`: no investigator call, escalations reach the writer uninvestigated, reviewer and guardrail still run |
| `test_known_answer_scoring_rules` | Path-(c) items and missed escalations unscored; correct/wrong/inconclusive; market-wide and idiosyncratic split; regime_change on a market-wide item = 0.5 in the lenient count only |
| `test_eval_cases_pass_config_validation` | Every case in `eval/cases.yaml`, merged with `thresholds.yaml`, passes all load-time validations; a benchmark-holding case fails. `tests/test_eval_cases.py` also checks the strata sizes, the seed-42 draw, the breach-cluster rule on cached prices, draft markers, and that no `expected` text names an outside event or quotes a figure |

The five highest-value tests: `test_backtest_no_lookahead` (the most common and
most embarrassing backtesting bug), `test_guardrail_catches_misattribution`
(the failure mode a naive numeric guardrail misses entirely),
`test_christoffersen_detects_clustering` (shows you know why one calibration
test isn't enough), `test_investigator_respects_iteration_cap` (an unbounded
agent loop is the signature failure of this architecture — having a named test
for it is the answer to "how do you stop it running forever"), and
`test_guardrail_catches_uncited_evidence` (enforces the core principle that an
LLM selects computations but never produces values).

`test_all_tools_runnable_from_send_payload` deserves special mention: it would
have caught, before a line of loop code was written, that three tools needed
`prices`/`volume` the fan-out never passed and two needed ticker series the
fetch never pulled. Assert the contract between dispatch and tools directly
rather than trusting that both sides were specified consistently.

**Mock the LLM in every investigator test.** These verify loop mechanics —
bounds, termination, state merging — not model quality. A test that calls a
real API is slow, costs money, and fails for reasons unrelated to your code.

`test_backtest_no_lookahead` is the highest-value test in the list — lookahead
bias is the single most common and most embarrassing bug in backtesting code,
and having a test named for it is itself a talking point.

## 16. Configuration

`config/portfolio.yaml`
```yaml
tickers: [AAPL, MSFT, NVDA, JPM, XOM]
weights: {AAPL: 0.25, MSFT: 0.25, NVDA: 0.20, JPM: 0.15, XOM: 0.15}
lookback_days: 504          # ~2 trading years
as_of: null                 # null = today (live run); a date = point-in-time
                            # run. Eval cases set this per case.
```

`config/thresholds.yaml`
```yaml
var_confidence: [0.95, 0.99]
vol_windows: [20, 60]
backtest_window: 250            # estimation window. Fetched as warm-up
                                # BEFORE the lookback window, so the test
                                # period = lookback_days (~504 days,
                                # ~25 expected breaches at 95%)
zscore_window: 60               # rolling baseline, excludes day t (§10.4)
zscore_threshold: 3.0

fat_tail_kurtosis: 25.0          # tuned on the eval set (T3.1), §11.2;
                                 # 3 would make the router a constant
iforest_contamination: 0.02      # JUSTIFY, don't default — see §10.4
                                 # record sensitivity check in README
iforest_random_state: 42

kupiec_alpha: 0.05
christoffersen_alpha: 0.05
min_breaches_for_conclusive: 5   # below this → status "inconclusive"
low_power_breach_threshold: 25   # below this → low_power_warning=True

min_observations: 250
top_anomalies_per_asset: 3
direction_lag_days: 20           # snapshot `change` is measured over this

guardrail_rel_tol: 0.01
max_corrections: 2               # self-correction rounds, then render flagged (T6.4)

escalation:
  recency_window_days: 5                 # paths (a)/(b) only see anomalies
                                         # from the last N trading days
  iforest_escalation_percentile: 0.005   # 0.5% — tighter than contamination
  breach_excess_multiple: 1.5            # paths (a)/(c) corroboration
  max_investigations: 3

investigator:
  max_iterations: 6              # per investigation
  recursion_limit: 25            # LangGraph backstop
  repeat_call_limit: 2           # identical signature before refusal
  timeout_seconds: 60
  whole_run_budget_seconds: 180
  benchmark_ticker: SPY
  sector_etfs: [XLK, XLF, XLE]
  peer_map:                      # EVERY portfolio ticker needs an entry,
    AAPL: [MSFT, GOOGL]          # validated at load time. An empty list is
    MSFT: [AAPL, GOOGL, ORCL]    # a valid, explicit "no natural peers".
    NVDA: [AMD, INTC, AVGO]
    JPM:  [BAC, GS, WFC]
    XOM:  [CVX, COP]

cache:
  max_age_hours: 24              # live runs only: refetch after one
                                 # trading day
  max_data_lag_business_days: 3  # stale if last date is this far behind
                                 # as_of; also used by data_quality_router

llm:
  model: null                    # fallback pipeline model for any provider;
                                 # the provider's own variable in .env
                                 # (OPENROUTER_MODEL, GROQ_MODEL,
                                 # CLAUDE_CLI_MODEL) overrides it. Provider
                                 # choice is .env only (§12.1)
  temperature: 0.2               # HTTP providers; claude-cli has no flag
  max_retries: 3
```

**Load-time validation — fail loudly, never degrade silently:**
1. Portfolio weights sum to 1.0 ± 0.001. Silent renormalization produces
   portfolio VaR numbers that are wrong in a way nobody notices.
2. **Every portfolio ticker has a `peer_map` entry.** The earlier config listed
   `[AAPL, MSFT, NVDA, JPM, XOM]` but omitted MSFT from `peer_map` — if MSFT
   escalated, `check_peer_correlation` would silently become unavailable with
   no indication why. An empty list is valid and explicit; a missing key is a
   config error.
3. The benchmark ticker resolves and is fetchable.
4. **The benchmark is not a portfolio holding.** `compare_to_benchmark` on
   the benchmark itself is meaningless, so this fails loudly.

**Tier resolution (not a validation failure):** a ticker is one tier or the
other. A peer or sector ETF that is also a holding is treated as a holding
and removed from `context_tickers`. The example config depends on this,
since AAPL and MSFT list each other as peers. A rule that rejected every
overlap would fail the shipped config at load. After resolution
`portfolio_tickers ∩ context_tickers = ∅`, so `MarketPanel.universe` never
contains duplicates.

**Loader behaviour (`adapters/config_loader.py`):**
- `load_config(portfolio_path, thresholds_path, *, benchmark_probe)` reads the
  two files; `build_config(portfolio, thresholds, *, benchmark_probe)` takes
  raw mappings, so eval cases (§14.1) go through the same validation.
- Every section must have exactly its documented keys. A missing or unknown
  key (for example a typo like `peer_maps`) is a `ConfigError`, never ignored.
- `portfolio.tickers` is optional; when absent the holdings are the `weights`
  keys (the eval-case shape). When present it must name the same holdings.
- Validations 1, 2 and 4 (plus an empty benchmark symbol) are collected and
  raised together as one `ConfigError` listing every problem.
- Validation 3's fetch check uses an injectable `benchmark_probe(ticker) ->
  bool` (default: yfinance returns recent prices). It runs only once the
  config is otherwise valid, so a broken file never hits the network. Tests
  always pass a fake probe.

## 17. Error handling matrix

| Failure | Handling | User sees |
|---|---|---|
| yfinance returns empty | Router → refetch once; if holdings are still missing, abort before `compute_risk` | Error naming the missing holdings |
| Portfolio ticker missing after refetch | Abort before `compute_risk`. **Never** drop and renormalize weights (§16) | Error naming the holding: fix the symbol or remove it from the config |
| Portfolio ticker < min_observations rows | Abort, same as missing | Error naming the holding and its row count |
| Covariance matrix singular | Fall back to diagonal (variance-only) | Warning: diversification benefit unavailable |
| Kupiec edge case (0 or all breaches) | Finite LR via `xlogy`; 0 breaches → `inconclusive`, all breaches → `miscalibrated`, note attached | ⚠ badge with explanation |
| LLM 429 / 5xx / overloaded (any provider) | Backoff retry ×3 | Spinner continues |
| LLM terminal failure (any provider; includes the Claude subscription's usage limit) | Node returns None, appends to errors | Dashboard shows metrics, commentary section shows failure notice |
| LLM provider misconfigured, or `claude-cli` with `RISKPILOT_HOSTED` set | Fails before any request, appends to errors | Same as a terminal failure, with the reason |
| Reviewer returns malformed JSON | Retry once, then inconclusive | ⚠ Review inconclusive |
| Investigator hits iteration cap | Conclude from evidence so far, `terminated_by="iteration_cap"` | Hypothesis shown with "capped" label |
| Investigator requests unknown tool | Return error into evidence, continue loop | Visible in evidence chain |
| Context ticker (peer/benchmark) unavailable | Tool returns "peer data unavailable" into evidence; run unaffected | Noted in evidence chain |
| Ticker has empty peer list | `check_peer_correlation` returns explicit "no peer group configured" | Noted in evidence chain |
| Whole-run budget (180 s) exhausted | Abandon remaining LLM stages: none starts past `run_deadline`; running investigations stop at it; a draft not yet reviewed and checked never renders; in a correction round the last checked text stands, flagged. The page stops waiting at the deadline (+2 s grace), never before the metrics are done | Metrics render; commentary section shows timeout notice |
| Diagnostic tool raises | Structured error in `result_values`, loop continues | Tool row shows failure in the chain |
| Investigator repeats identical call | Refusal note returned instead of re-running | Visible in evidence chain |
| One investigation fails entirely | The `investigate` wrapper catches it and returns a `terminated_by="error"` result for that ticker; other `Send` branches unaffected | That ticker shows "investigation unavailable" |
| Investigator timeout (60s) | No new LLM call past the deadline; the wrapper stops waiting at it. `terminated_by="error"`; the evidence so far and the latest working hypothesis are kept, as on the cap | Hypothesis shown, marked timed out |
| Self-correction exhausts 2 retries, or another round couldn't change anything (§10.5) | Render with guardrail flags | ⚠ badge + retry count |
| Guardrail finds unverified claims | Render anyway, flagged | ⚠ N unverified claims + detail expander |

The consistent rule: a failure in the LLM half never blocks the quantitative
half from rendering. The numbers are the product; investigation and narration
are the wrapper. Every LLM-side failure degrades to "metrics without
commentary," never to a crash or a blank page.

## 17.1 Latency and cost budget

Worst-case LLM calls per run: up to 18 investigation calls (3 tickers x 6
iterations, parallel via `Send`), plus writer, reviewer, and up to 2 correction
cycles of writer+reviewer = **~24 calls**. Because investigations fan out,
wall-clock is roughly 6 sequential rounds plus 5 calls, not 24 round-trips.

| Path | P50 target | P99 target |
|---|---|---|
| No escalation | 15 s | 30 s |
| 1 escalation | 35 s | 75 s |
| 3 escalations + 1 correction retry | 60 s | 120 s |

**Design consequences — the dashboard is built around these, not around an
assumption of instant refresh:**

```python
# Render deterministic results BEFORE LLM stages complete.
for chunk in graph.stream(initial_state, stream_mode="updates"):
    if "compute_risk" in chunk:   render_metrics(chunk)      # ~2s in
    if "backtest_var" in chunk:   render_backtest(chunk)     # ~3s in
    if "investigate" in chunk:    render_progress(chunk)     # live
    if "guardrail_check" in chunk: render_commentary(chunk)  # last
```

- The numbers are the product; commentary is the wrapper. Nobody should watch a
  spinner while an agent thinks about a table that computed in two seconds.
- Stream per-stage progress ("investigating NVDA — 3 of 6 tools called"), not
  one opaque spinner.
- Timeouts: 60 s per investigation, 180 s whole-run. On budget exhaustion,
  abandon remaining LLM stages and render metrics-only.
- The **Run** button must be explicit. Streamlit reruns top-to-bottom on every
  widget interaction; a graph invocation on import is a bug with a bill
  attached.

Log per-stage latency and token counts every run so the eval reports measured
distributions rather than these estimates.

**As built (T7.1).** The budget is `investigator.whole_run_budget_seconds`
(180), read by `build.budget_seconds(cfg)`. `run`/`stream.start_run(...,
budget=)` set `run_deadline = clock() + budget` in state; None (tests, eval
scripts) means no budget. It counts from the start of the run, market data
included. `write_commentary` and `review_commentary` check it before calling
(`nodes.budget_spent`) and set `budget_exhausted`; `after_writer` and the new
`after_review` edge then end the run, so the guardrail never checks, and the
page never shows, an unreviewed draft. The `investigate` wrapper folds
`run_deadline` (in the `Send` payload) into its own deadline, with a message
naming the run budget (`deadline_reason`). Per-stage timing:
`RunHandle.timeline` (when each node finished) is shown under "Run details"
and kept in stored runs. `eval/timed_run.py` prints it per date, with
per-stage LLM usage and whether the run fit the budget (`--no-budget`
measures past it).

**Measured (2026-12-06, `claude-cli`, `claude-opus-5-5`, warm cache, March
2020, 3 escalations per run, no budget):**

| Stage | Time |
|---|---|
| Deterministic half (fetch from cache → `select_escalations`) | 0.5 s |
| Investigations (3 in parallel, 2–3 tool calls each; about 5–7 s per investigator turn) | 17–30 s |
| Writer, first draft | 34–37 s |
| Reviewer | 16–25 s |
| Each correction round (writer 9–13 s + reviewer 14–15 s) | 23–28 s |
| **Whole run**: 0 / 1 / 2 correction rounds | **89.8 / 98.5 / 124.7 s** |

All three fit the 180 s budget, but the correction paths miss the targets
above: 98.5 s against P50 60 s with one correction, and 124.7 s against P99
120 s with two. A rough worst case is about 158 s, plus a cold market-data
fetch: every investigation at the 6-turn cap (~40 s), the writer, the
reviewer, and two correction rounds. That leaves about 20 s of headroom.
Past it, the budget cuts the correction round and the last checked text
renders flagged.

## 18. Build order

Follows the requirements milestones, with the dependency each step unblocks:

1. `models.py` + `config_loader.py` + `market_data.py` — `MarketPanel` with **adj_close AND volume**, two-tier universe (portfolio + benchmark/peers/sector ETFs), cache TTL, and all four load-time validations. Get the universe right here; three tools and the whole escalation path depend on it.
2. `returns.py` + `risk.py` (single-asset) + `test_risk.py` — the deterministic core.
3. Minimal Streamlit showing a metrics table — proves the loop end to end early.

**Steps 4–6 are independent of each other.** Switch between them when stuck:
4. Portfolio math — historical simulation VaR, var-cov comparison, covariance, diversification + tests.
5. `backtest.py` — rolling out-of-sample VaR, Kupiec, Christoffersen, three-state status, no-lookahead test.
6. `anomaly.py` — both detectors, contamination sensitivity check, agreement merge logic + tests.

7. `graph/` — wire the main nodes, the two deterministic routers, and the **escalation router with all three eligibility paths** (§11.3). Run headless and confirm escalation actually fires on a known-turbulent window before building anything that depends on it.

**Steps 8, 9 and 10 are independent.** The tools need no LLM; the guardrail needs no LLM:
8. `core/diagnostics.py` — all 8 tools as plain functions + `test_diagnostics.py`. **Build and test these before the loop exists.**
9. `agents/commentary.py` + LLM adapter (§12.1).
10. `core/guardrail.py` — checks 1–3 + planted-failure tests (checks 4–5 wait on the investigator).

11. `agents/investigator.py` + `graph/subgraph.py` — the ReAct loop, bounds, `Send` fan-out. **Test with a mocked LLM first**: a scripted always-call-tool mock proves the iteration cap fires, and a scripted conclude mock proves termination. Only then connect a real model.
12. Guardrail checks 4–5 — causal gating on hypothesis, evidence-chain citation verification.
13. `agents/reviewer.py` + three-verdict validation + `reviewer_log.jsonl`.
14. Self-correction cycle — guardrail → writer, max 2 retries.

**Steps 15 and 16 are independent:**
15. Dashboard polish — heatmap, badges, evidence-chain panel, agreement labels, low-power caveats.
16. `eval/` — stratified cases, judge harness, reliability checks, investigator metrics, ablation run.

Four rules that matter more than the ordering:

**Build the deterministic core before touching an LLM.** Starting at the
commentary layer means debugging prompts against risk numbers you haven't yet
verified, with no way to tell which half is wrong.

**Build the tools before the loop.** Debugging an agent loop and an untested
tool simultaneously is how you lose a weekend. When the loop misbehaves you
want to already know the tools are correct.

**Mock the LLM when testing the loop.** Bounds, termination, and state merging
are mechanical properties. Testing them against a live API is slow, costs
money, and fails for unrelated reasons.

**Turn on both logs the first time each agent runs.** The reviewer base rates
and every investigator metric in §14.3 are reconstructed from
`reviewer_log.jsonl` and `investigator_log.jsonl`. Without them you'll re-run
the whole eval set at the end to produce numbers you could have collected for
free.
