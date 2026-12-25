# RiskPilot — Project Requirements Document

**Version:** 2.0 (upgraded scope)
**Status:** Pre-build / planning
**Author:** [your name]
**Last updated:** 2026-08-13

---

## 1. Overview

RiskPilot is a multi-agent, LangGraph-orchestrated pipeline that retrieves market
data, computes single-asset and portfolio-level risk metrics, detects anomalies,
validates its own risk estimates through backtesting, generates natural-language
risk commentary via an LLM (a provider chosen per use, §6.1), and displays everything
in a live Streamlit dashboard.

This version upgrades the original scope from a linear "fetch → compute → detect
→ write" pipeline into a system with genuine agentic decision-making, portfolio-
level risk awareness, self-validation (backtesting), and an LLM output guardrail —
so the project can withstand deeper technical questioning (interviews, code
review, etc.) rather than reading as a stitched-together demo.

**Note on the Reviewer Agent (Section 4.7)**: this component is a scoped-down
adaptation of the *Disagree-or-Commit (DoC)* protocol from Yang et al.,
"FinCom: A Financial Multi-Agent Demo with Disagree-or-Commit Deliberation"
(arXiv:2606.00939, 2026) — a multi-agent financial system built around three
LLM specialists that must explicitly critique or endorse each other's
reasoning rather than passively agree. RiskPilot borrows the DoC
coordination *pattern* (one writer, one reviewer, forced explicit verdict)
without adopting the full committee architecture, since RiskPilot's core
value is deterministic quantitative risk computation rather than multi-agent
qualitative reasoning.

---

## 2. Goals

- Produce a working, end-to-end automated risk reporting pipeline.
- **Include at least one component that genuinely requires an agent framework**:
  a cyclic, tool-using investigation loop whose step count and tool sequence are
  determined at runtime by intermediate findings, not fixed in advance (§4.6).
- Use LangGraph's conditional branching for routing decisions that *do* have a
  reliable heuristic. **This routing is deterministic and rule-based, not
  LLM-driven** — see §4.4. The distinction between routing (rule-based) and
  investigation (agentic) is deliberate and defensible.
- Compute risk at both the single-asset and portfolio level, using a
  *consistent* methodology across both.
- Validate risk estimates statistically, while being explicit about the limits
  of that validation at realistic sample sizes.
- Guard LLM-generated commentary against factual drift, including non-numeric
  failure modes.
- Ship a usable dashboard, not just a script.

**Terminology note:** this system has two distinct kinds of "agent." The
Conditional Routing Node (§4.4) is a deterministic rule-based router — the word
"agentic" there refers only to LangGraph's branching. The Risk Investigator
(§4.6) is a genuine ReAct agent: it reasons over accumulated evidence, selects
its next tool, and decides when to stop. Be precise about which one you mean;
conflating them is the thing an interviewer will catch.

**Amended core principle:** the original design said "deterministic core,
probabilistic edge." With the Investigator, this becomes: *every computation is
deterministic; an LLM decides which computations to run.* No LLM produces a
number. The Investigator selects tools and forms a hypothesis; each tool it
calls is pure Python, and every claim in its output traces to a logged tool
result.

### Non-goals (v1)
- Real-time/streaming market data (daily/end-of-day data is sufficient).
- Live trading integration or order execution.
- Multi-user auth, persistence layer, or production deployment infra.
- Options/derivatives risk (equities/ETFs only for v1).

---

## 3. System Architecture

```
                        ┌────────────────────┐
                        │   Data Retrieval    │
                        │   (yfinance)         │
                        └─────────┬───────────┘
                                  │
                        ┌─────────▼───────────┐
                        │  Risk Calculator     │
                        │  - Historical VaR    │
                        │  - Rolling volatility│
                        │  - Correlation /     │
                        │    covariance matrix │
                        │  - Portfolio VaR     │
                        └─────────┬───────────┘
                                  │
                        ┌─────────▼───────────┐
                        │  VaR Backtest Node   │
                        │  - Breach counting   │
                        │  - Kupiec test       │
                        └─────────┬───────────┘
                                  │
                        ┌─────────▼───────────┐
                        │ Agentic Decision Node│
                        │ picks anomaly method │
                        │ based on data shape/ │
                        │ backtest result      │
                        └────┬─────────────┬───┘
                             │             │
                   ┌─────────▼───┐   ┌─────▼──────────┐
                   │  Z-score     │   │ Isolation Forest│
                   │  detector    │   │ detector         │
                   └─────────┬───┘   └─────┬──────────┘
                             │
                   ┌─────────▼───────────┐
                   │  merge_anomalies     │
                   │  (agreement logic)   │
                   └─────────┬───────────┘
                             │
                   ┌─────────▼───────────┐
                   │ escalation check     │
                   └────┬────────────┬───┘
              escalated │            │ none
                        │            │
        ╔═══════════════▼═══════╗    │
        ║ RISK INVESTIGATOR      ║    │   ← CYCLIC SUBGRAPH
        ║ (one per esc. ticker,  ║    │     fan-out at runtime
        ║  max 3, runtime shape) ║    │
        ║                        ║    │
        ║  ┌──────────────────┐  ║    │
        ║  │ investigator LLM │◄─╫────╫──┐
        ║  │ reason → select  │  ║    │  │
        ║  │ tool, or conclude│  ║    │  │
        ║  └────┬─────────┬───┘  ║    │  │
        ║       │         │ done ║    │  │
        ║  ┌────▼─────┐   │      ║    │  │
        ║  │ tool node│───╫──────╫────╫──┘
        ║  │ (deterministic)     ║    │   evidence appended
        ║  └──────────┘   │      ║    │   max 6 iterations
        ║                 │      ║    │
        ║      InvestigationResult    │
        ╚═════════════════╪══════╝    │
                          └──────┬─────┘
                   ┌─────────────▼──────┐
                   │  write_commentary   │  ← LLM
                   └─────────┬──────────┘
                             │            ◄──────────────┐
                   ┌─────────▼──────────┐                │
                   │  review_commentary  │  ← LLM (DoC)   │
                   └─────────┬──────────┘                │
                             │                            │
                   ┌─────────▼──────────┐                │
                   │  guardrail_check    │                │
                   │  (deterministic)    │                │
                   └────┬───────────┬───┘                │
                 passed │           │ failed, retries<2  │
                        │           └────────────────────┘
                        │             SELF-CORRECTION CYCLE
                        ▼
                       END

              (offline, run separately)
                        ┌─────────────────────────┐
                        │  Eval Harness            │
                        │  LLM-as-Judge scoring on │
                        │  stratified test cases   │
                        └─────────────────────────┘
```

**Two genuine cycles** (edges back to already-visited nodes, which a DAG cannot
express): the Investigator's reason→act→observe loop, and the guardrail→writer
self-correction loop. Plus **runtime fan-out** — the number of parallel
Investigator branches equals the number of escalated tickers, unknown until the
backtest completes. These are what make LangGraph load-bearing rather than
decorative.

---

## 4. Functional Requirements by Component

### 4.1 Data Retrieval Agent

**Two-tier ticker universe** *(corrected — the diagnostic tools need data the
portfolio list doesn't contain)*

The Investigator's `compare_to_benchmark` and `check_peer_correlation` tools
need price history for tickers the user never selected. Those tools live in
`core/` and may not perform I/O (§ layering rule), and lazy-fetching inside a
subgraph would violate that boundary. The fetch therefore covers a superset,
resolved once at load time:

```
portfolio_tickers = config.portfolio.tickers        # user's holdings
context_tickers   = ({benchmark} ∪ {sector_etfs} ∪ ⋃ peer_map.values())
                    \ portfolio_tickers
universe          = portfolio_tickers ∪ context_tickers   # disjoint
```

A peer or sector ETF that is also a holding (in the example config AAPL and
MSFT are each other's peers) stays in the portfolio tier. That is resolution,
not an error. The benchmark is the exception: holding it is a config error,
because `compare_to_benchmark` would compare a ticker against itself.

The two tiers are treated differently everywhere downstream:

| | Portfolio tickers | Context tickers |
|---|---|---|
| Included in portfolio VaR / covariance | Yes | **No** |
| Eligible for anomaly detection | Yes | No |
| Eligible for escalation | Yes | **No** |
| Backtested | Yes | No |
| Available to diagnostic tools | Yes | Yes |
| Failure blocks the run | Yes | **No** — degrades gracefully |
| Shown on the dashboard | Yes | Only inside evidence chains |

A missing context ticker must never fail a run or trip
`data_quality_router` — the affected tool returns a structured "peer data
unavailable" result into the evidence chain and the investigation continues.
Context tickers are excluded from staleness-triggered refetch for the same
reason: the user's portfolio drives run quality, not a peer ETF.

**OHLCV, not just close** *(corrected — the design doc previously narrowed the
schema to price-only)*

`check_volume_profile` and the isolation forest's `volume_z` feature both need
volume, which the earlier `[dates × tickers]` price matrix couldn't carry. The
adapter returns a panel with at minimum `adj_close` and `volume` per ticker,
and both are threaded through to `core/` and into the investigation subgraph.

- Configurable lookback window (default: 2 years daily).
- **Backtest warm-up history.** The fetch also pulls `backtest_window` (250)
  trading days *before* the lookback window, so the rolling backtest (§4.3)
  can test every day of the lookback window. Risk metrics and anomaly
  detection use the lookback window only; the warm-up rows feed only the
  backtest's estimation windows.
- Handle missing data / delisted tickers gracefully, never with a crash.
  Context tickers: skip + log. Portfolio tickers: stop the run with a clear
  error naming the holding. Skipping a holding would mean renormalizing the
  weights, which produces portfolio VaR that is wrong in a way nobody
  notices.
- Cache pulled data locally (parquet) to avoid repeated API calls during dev.
- **Point-in-time runs.** Every run has an `as_of` date (default: today). The
  adapter returns only rows dated on or before `as_of`, and every
  date-relative rule downstream (staleness, recency, rolling windows) is
  measured from `as_of`, never from the wall clock. Without this the eval
  harness (§4.11), whose cases are historical dates, cannot run: every case
  would read as stale data, and rows after the case date would leak into
  the "current" snapshot.
- **Cache invalidation is mandatory, not optional.** The cache records a fetch
  timestamp and the last data date. For a live run (`as_of` = today) it is
  invalidated when the fetch is older than one trading day, or when the last
  data date is more than 3 business days behind `as_of`. For a historical
  run, rows up to `as_of` don't change, so the fetch-age rule doesn't apply:
  the cache is valid if it covers the window ending at `as_of`. Every cache
  read logs the data's age, displayed on the dashboard.
  - Rationale: an unbounded cache silently serves frozen prices forever, which
    manufactures exactly the stale-data condition §4.4 exists to detect. The
    detector would then be catching a bug in our own storage layer and
    reporting it as a market observation.
- **Load-time validation** (fail loudly, don't degrade silently):
  - portfolio weights sum to 1.0 ± 0.001
  - every portfolio ticker has a `peer_map` entry — otherwise
    `check_peer_correlation` silently becomes unavailable for that ticker with
    no indication why. A ticker with no natural peers must be given an explicit
    empty list, so the omission is a stated decision rather than an oversight.
  - the configured benchmark resolves to a fetchable ticker
  - the benchmark is not also a portfolio holding

### 4.2 Risk Calculator Agent
- **Historical VaR** (95% and 99% confidence) per asset, from the empirical
  return distribution — no distributional assumption.
- **Rolling volatility** (e.g., 20-day and 60-day windows, annualized).
- **Portfolio-level risk**:
  - Correlation matrix and covariance matrix across held assets (reported for
    interpretation and to compute diversification benefit).
  - **Portfolio VaR via historical simulation** — construct the historical
    series of portfolio returns by applying *current* weights to each
    historical day's asset returns, then take the empirical percentile of that
    series. This is the primary portfolio VaR figure.
  - **Variance-covariance portfolio VaR is computed as a secondary,
    comparison figure only** and displayed alongside the historical number.
- **Methodological consistency requirement**: single-asset and portfolio VaR
  must use the same estimation method by default. Using empirical percentiles
  per asset and then switching to a parametric method for the portfolio is an
  internal inconsistency — the parametric method assumes joint normality,
  which is the exact assumption historical VaR was chosen to avoid.
  - The variance-covariance figure is retained deliberately: showing both, and
    explaining where they diverge (they diverge most in fat-tailed periods,
    which is the interesting case), is a stronger result than picking one.
  - Note the honest trade-off: historical simulation at portfolio level assumes
    the current weights were held throughout history and that the past return
    distribution is representative. It is not assumption-free, just differently
    assumed.
- Output: a structured risk snapshot (per-asset + portfolio) passed downstream.

### 4.3 VaR Backtesting Node
- Compare realized returns against **rolling out-of-sample** VaR estimates
  (each day's VaR uses only prior data — in-sample backtesting is circular).
- **The test period is the full lookback window (~504 days)**, with each
  day's VaR estimated from the 250 days before it, using the warm-up history
  from §4.1. Without the warm-up, a 504-day fetch minus a 250-day estimation
  window leaves ~254 test days and ~13 expected breaches. That's half the
  sample the power discussion below assumes, so `low_power_warning` would
  fire on every run.
- Count VaR **breaches** (days where the loss exceeded the VaR estimate).
- Compare observed breach rate to expected breach rate (~5% for 95% VaR).
- Implement the **Kupiec proportion-of-failures (PoF) test** for unconditional
  coverage.
- Implement **Christoffersen's independence test** alongside Kupiec. Kupiec
  only asks whether the *number* of breaches is right; Christoffersen asks
  whether they are *independently distributed* or clustered. Clustered breaches
  indicate a model that fails exactly when it matters most, and Kupiec is blind
  to this by construction.

**Known limitation — state this, don't hide it:**
Kupiec's PoF test has weak statistical power at the sample sizes available
here. With ~500 daily observations at 95% confidence, the expected breach count
is only ~25, and the test will frequently fail to reject genuinely
miscalibrated models (Type II error) and will occasionally reject well-
calibrated ones. The dashboard must therefore:
- report the raw breach count and expected count as the primary figures,
- report the p-value with an explicit low-power caveat rather than a bare
  pass/fail badge,
- present calibration as a three-state outcome — `calibrated`,
  `miscalibrated`, `inconclusive` (insufficient sample) — never a binary.

**Consequence for downstream logic**: because this signal is statistically
noisy, a failed Kupiec test alone must **not** drive escalation. See §4.4.

### 4.4 Conditional Routing Node *(renamed from "Agentic Decision Node")*
This node was previously described as making "genuine agentic decisions." That
was overclaiming. What it actually does is evaluate a small set of
deterministic rules over upstream-computed values and select a branch. It is a
rule-based router, and the term "agentic" here refers only to LangGraph's
graph-branching capability — not to autonomous judgment.

**Why rule-based rather than LLM-driven** (be ready to say this verbatim): the
routing decision has a clear, cheap, reliable heuristic. Routing it through an
LLM would add latency, cost, nondeterminism, and a new failure mode in exchange
for no accuracy gain on a decision a five-line function already makes
correctly. Choosing *not* to use an LLM where it adds nothing is itself the
engineering judgment being demonstrated.

Responsibilities:
- Select the anomaly detection path (z-score alone, or z-score plus isolation
  forest) based on sample size, distribution shape, and backtest status.
  Z-score runs alone on near-normal data, where its ±3σ threshold is valid;
  the forest is added when tails are fat or VaR is miscalibrated. The
  kurtosis threshold is tuned so the router actually splits cases (single
  stocks commonly exceed excess kurtosis 3), and the branch split is
  reported.
- Trigger a single bypass-cache refetch when data appears stale or frozen
  (bounded retry — never loops).
- Set an escalation flag on an asset. **Escalation is OR-gated on the anomaly
  signal, with backtest evidence used to set priority — not as a
  precondition.** See §4.5a for the full rule and the reasoning behind the
  change from the earlier AND-gate.

### 4.5 Anomaly Detection
- **Z-score method**: flag rolling volatility / return z-scores beyond a
  configurable threshold (default ±3), measured against a rolling baseline of
  the `zscore_window` (default 60) trading days *before* each day, so a spike
  can't dampen its own score.
- **Isolation Forest** (scikit-learn): fit on rolling-window features
  (return, volatility, volatility change, volume z-score) to flag multivariate
  outliers.
  - **The `contamination` parameter must be justified, not defaulted.** It
    directly sets the flag rate — `contamination=0.02` on 500 observations
    means the model will return ~10 anomalies no matter what the data looks
    like, including in a genuinely calm period. Choose the value by running a
    sensitivity check across 0.01/0.02/0.05 on both a known-turbulent and a
    known-calm window, record the results in the README, and be prepared to
    say why you landed where you did.
  - Also note: a few hundred daily observations is a small sample for a tree
    ensemble. Treat isolation forest output as a secondary signal, not
    authoritative.
- Both methods' outputs are normalized into a common `AnomalyRecord` schema.

**Detector disagreement resolution** *(previously unspecified)*
When both detectors run, they will frequently disagree. Disagreement is
information and must not be silently collapsed. Every anomaly record carries an
`agreement` field:
- `both` — flagged by z-score and isolation forest → severity promoted one
  level; strongest signal.
- `zscore_only` — a large move in a single dimension. Often a genuine
  univariate spike.
- `iforest_only` — an unusual *combination* of otherwise normal values.
  Weaker on its own; kept at severity `low` unless corroborated.

Ranking rule for what reaches the Commentary Writer: `both` first, then
`zscore_only`, then `iforest_only`, capped at the top N per asset
(default 3). The agreement status is passed to the writer and displayed on the
dashboard, so "both detectors flagged this" versus "only the forest flagged
this" is visible rather than flattened into an undifferentiated list.

### 4.5a Escalation rule *(corrected — replaces the earlier AND-gate)*

The previous rule was:
```
escalate = high_severity_anomaly AND (breach_count > 1.5×expected
                                      OR christoffersen fails)
```
This had two defects that would have kept the Investigator from firing in
normal markets — which is fatal for the component the architecture exists to
showcase.

**Defect 1 — timescale mismatch.** The anomaly signal describes *one day*; the
backtest signal is a property of the *entire ~500-day window*. A single sharp
anomalous day will almost never move a 500-day breach count by 50% or flip a
clustering test. Requiring both meant that a genuinely interesting single-day
event would be filtered out whenever the rest of the window was unremarkable —
which is most of the time. Backtest miscalibration is legitimate *context* for
an anomaly; there was never an argument for making it a *precondition*.

**Defect 2 — the isolation forest could never escalate anything.** §4.5's
agreement logic clamps `iforest_only` records to `severity="low"` by design, so
they could never satisfy `has_high_severity_anomaly`. The only anomalies able
to escalate were ones z-score also caught. That structurally excluded the exact
multivariate outliers the isolation forest was added to find — its output could
ride along as context on a z-score-driven escalation, but never independently
cause one. The detector was doing work no downstream consumer could act on.

**Corrected rule — OR-gated, with backtest evidence setting priority:**

```
recent(r) = r.observed_on within the last `recency_window_days`
            (default 5) trading days up to as_of

escalation_eligible(ticker) if ANY of:
    (a) a recent "both" or "zscore_only" anomaly with severity == "high"
    (b) a recent day the isolation forest flagged ("iforest_only" or
        "both") whose isolation score is in the bottom
        `iforest_escalation_percentile` (default 0.5%) of scores for that
        ticker — the extreme-multivariate escape hatch
    (c) backtest status == "miscalibrated" AND breach_count > 1.5 × expected
        — a window-level problem worth investigating on its own

priority(ticker):
    high   = anomaly trigger AND corroborating backtest evidence
    medium = anomaly trigger alone
    low    = backtest evidence alone

escalated = top `max_investigations` (default 3) by priority,
            ties broken by anomaly severity then |score|
```

**On recency — paths (a) and (b) only look at the last few days.** Anomaly
detection scans the whole ~500-day window, but escalation answers "is
something happening *now* that needs investigating." Without a recency
filter the gate is open on every run: path (b) is defined against the
ticker's own score distribution, so the bottom 0.5% always contains ~2–3
days somewhere in the window *by construction*, and a |z| > 4 day somewhere
in two years of a single stock is near-certain. Every ticker would be
eligible every run, the Investigator would always fire at the cap, and the
calm-window negative cases could never come out clean. Older anomalies still
reach the Commentary Writer and the dashboard; they just don't dispatch an
investigation. Path (c) is a window-level property and has no recency
filter.

**On (b) — the isolation forest escape hatch.** Severity stays clamped to
`"low"` for *display and ranking*, because an iforest-only flag really is
weaker evidence and shouldn't outrank a confirmed spike in the commentary. But
severity and escalation-eligibility are now decoupled: an isolation score in
the extreme tail is worth a look even without z-score corroboration, precisely
because "unusual combination of individually-normal values" is the thing no
other component in the system can detect. The percentile threshold is
deliberately tight (0.5%, not the 2% `contamination` rate) so this path fires
rarely rather than escalating every routine forest flag: ~2–3 qualifying days
per ticker per 500-day window, and with the 5-day recency filter a given run
sees one only a few percent of the time.

**On (c) — backtest-only escalation.** A model breaching 40 times when 25 were
expected is a real problem even on a day with no anomaly. This was previously
unreachable: the old rule required an anomaly. It now escalates at `low`
priority, and the Investigator's `check_breach_clustering` and
`check_data_integrity` tools are well suited to it.

**Consequence for the eval (§4.11).** Escalation frequency is now a reported
metric. The ablation study is only meaningful if escalation actually fires
across the test set — if fewer than ~5 of the 18 eval cases escalate, the
thresholds are too tight and the ablation is measuring nothing. Tune on the
eval set and report where you landed.

### 4.6 Risk Investigator — cyclic ReAct subgraph *(the genuinely agentic component)*



**The problem it solves.** The pipeline can detect that an asset's volatility
spiked. It cannot say whether the spike is idiosyncratic or market-wide,
transient or a regime change, real or a data artifact — because answering that
requires running further analysis, and *which* analysis to run depends on what
the previous one returned. There is no fixed sequence and no reliable heuristic
for "given that peer correlation held but volume didn't confirm, what should I
check next." That is a judgment task, and it is the one place in this system
where an LLM earns its cost.

**Trigger.** One Investigator subgraph runs per escalated ticker (§4.4), capped
at `max_investigations` (default 3). Non-escalated tickers skip it entirely.

**Loop structure.**
```
investigator (LLM: review evidence → pick next tool, or conclude)
      │
      ├──► tool node (deterministic) ──► append to evidence log ──┐
      │                                                            │
      │◄───────────────────────────────────────────────────────────┘
      │
      └──► conclude: emit InvestigationResult
```
The LLM sees the full accumulated evidence log on every iteration. It chooses
one tool per turn, or declares the investigation complete.

**Diagnostic toolbox** — all deterministic Python, all reusing existing modules:

| Tool | Question it answers |
|---|---|
| `compare_to_benchmark(ticker, date)` | Idiosyncratic or market-wide? Was benchmark vol elevated the same day? |
| `check_peer_correlation(ticker, window)` | Did correlation to sector peers break down, or did they move together? |
| `recompute_vol(ticker, date)` | Does the spike survive at other window lengths (10/20/60 days), or is it a 20-day artifact? |
| `check_volume_profile(ticker, date)` | Volume confirmation, or a thin-liquidity print? |
| `find_historical_analogs(ticker, date, window)` | When did this pattern (the `window` days to `date`) occur before in this series, and what followed? |
| `decompose_drawdown(ticker, window)` | Single-day shock or slow grind? |
| `check_breach_clustering(ticker)` | Isolated VaR breach or part of a cluster? |
| `check_data_integrity(ticker, date)` | Gaps, zero-volume days, or repeated prices around the flagged date? |

The signatures show what the LLM supplies: only `ticker`, `date` and
`window`. The data each tool reads (prices, volume, returns, backtest,
peers, benchmark) comes from the investigation's state, never from the LLM
(design §12.0).

**Output — `InvestigationResult`:**
- `hypothesis`: one of `idiosyncratic`, `market_wide`, `regime_change`,
  `data_artifact`, `inconclusive`
- `confidence`: `low` | `medium` | `high`
- `evidence_chain`: ordered list of (tool called, arguments, result summary)
- `reasoning`: how the evidence supports the hypothesis
- `n_iterations`, `terminated_by`: `concluded` | `iteration_cap` | `error`

**`inconclusive` is a first-class outcome.** An investigator that always
reaches a confident hypothesis is producing narrative, not analysis. The prompt
must state that concluding `inconclusive` with the evidence gathered is
correct and expected behaviour when the data doesn't support a call.

**Safety bounds — mandatory, not optional:**
- `max_iterations` per investigation (default 6). Hitting the cap emits the
  hypothesis-so-far with `terminated_by: iteration_cap`, never an error.
- `recursion_limit` set on the subgraph as a hard backstop.
- No tool may be called more than twice with identical arguments — repeated
  identical calls are a loop symptom, and the second one returns a note saying
  so rather than the same result again.
- Tool failures return a structured error into the evidence log; the
  investigator continues rather than crashing.

**Why this requires LangGraph, specifically** (be ready to say this):
- It is a **cycle** — an edge back to a node already visited. A DAG cannot
  express it, and a fixed `for` loop isn't equivalent because neither the
  iteration count nor the tool sequence is known before running.
- **State accumulates across iterations** via reducers; each LLM turn sees all
  prior evidence.
- **Runtime fan-out**: the number of parallel investigation branches equals the
  number of escalated tickers, which isn't known until the backtest completes.
  The graph shape is determined at execution time.
- **Checkpointing** means a failure investigating ticker 3 doesn't discard
  completed work on tickers 1 and 2.

**Known new failure mode — must be measured, not assumed away:** the agent may
call tools that don't advance the hypothesis. The eval harness (§4.11) reports
**tool-call efficiency**: the proportion of calls whose result changed the
working hypothesis or confidence. A low number is a real finding worth
reporting, not something to hide. A call's effect is only visible on the
LLM's *next* turn, so it is labelled after the fact. The final call before
an iteration cap, whose result the LLM never reads, is excluded rather than
counted as unhelpful.

### 4.6a Self-correcting writer loop *(cheap add-on, reuses cycle machinery)*
When the guardrail (§4.9) fails, route back to the Commentary Writer with the
specific failed claims and instructions to correct them — maximum 2 retries,
then render with failures flagged as before. It stops sooner when another round
couldn't change anything (design §10.5). This is a second genuine cycle,
nearly free once the Investigator's loop infrastructure exists. It is a
correction loop, not judgment; describe it as such.
### 4.7 Commentary Writer Agent
- LLM call through the configured provider (§6.1): OpenRouter or Groq on
  their free tiers for the hosted demo, the Claude CLI for local testing and
  the eval. Provider and model are configurable without touching code.
- Input: structured risk snapshot + backtest results + anomaly records +
  **`InvestigationResult` for any escalated ticker**.
- Output: desk-style natural language commentary per flagged asset + a
  portfolio-level summary paragraph.
- Prompt must instruct the model to only reference numbers present in the
  structured input (no invented figures).
- **Causal language discipline** (prevents guardrail retry churn): use
  EXPLANATORY phrasing ("driven by", "due to") *only* for tickers with an
  investigation; use RELATIONAL phrasing ("as", "reflecting", "alongside") for
  portfolio-level and non-escalated content. The guardrail enforces this, but
  relying on enforcement alone means the self-correction loop fires on every
  run.
- **For escalated tickers, the commentary must state the investigator's
  hypothesis and cite its evidence chain** — and must state `inconclusive`
  plainly when that is the finding, rather than reaching for a tidier story.

### 4.8 Reviewer Agent — Disagree-or-Commit *(new, inspired by FinCom / arXiv:2606.00939)*
- A second, independent LLM call (same provider as the writer, §6.1) that reviews the Commentary
  Writer's draft against the same structured risk snapshot it was given —
  not a rubber stamp, a real second pass.
- The reviewer returns one of **three** verdicts:
  - **Disagree**: name a specific error, unsupported claim, or materially
    important omission, and provide corrected text for each affected section
    (portfolio summary or a specific ticker). Unaffected sections keep the
    draft's text.
  - **Commit**: affirm the draft is accurate, and add one new supporting
    observation drawn from the data that the draft did not mention.
  - **Affirm**: the draft is accurate and complete, and there is no
    substantive observation left to add.

**Why three verdicts and not two** *(design correction)*
The original two-verdict design copied FinCom's DoC protocol directly, which
forces the reviewer to either disagree or produce a new observation on every
single call. That creates pressure to manufacture dissent or pad a trivial
restatement when the draft is simply fine — a performative version of the
sycophancy problem DoC is meant to solve, just inverted. Forcing an output
shape produces output in that shape whether or not it is warranted.

Adding `affirm` gives the reviewer a truthful exit. The trade-off is that a
lazy model may over-select `affirm` — which is precisely why the disagree rate
must be measured rather than assumed (below).

**Required measurement — not optional**
A single "at least one disagree happened" anecdote establishes nothing. The
eval harness (§4.10) must report:
- **Verdict base rates** across all eval runs (% disagree / commit / affirm).
- **Correlation with the guardrail**: do reviewer disagreements co-occur with
  guardrail failures more often than chance? If the disagree rate is
  uncorrelated with any independent signal of a problem, the reviewer is
  producing noise and should be reported as such.
- **A qualitative audit of `commit` observations**: sample 10 and classify each
  as substantive or a trivial restatement of the draft. Report the ratio. If
  most added observations are padding, say so — that's a real finding about
  the pattern, and reporting it honestly is more impressive than hiding it.
- **A planted-error test**: feed the reviewer drafts with deliberately injected
  errors and measure the catch rate. This is the reviewer's actual precision
  and recall, as opposed to its self-reported activity level.

- Output: the verdict, reasoning, and final text are all stored and surfaced on
  the dashboard — a disagreement is visible to the user, not silently
  overwritten.
- Scope note: this is a lightweight, prompt-only pattern (one writer, one
  reviewer), not FinCom's full 3-agent committee. If the measurements above
  show the reviewer adds nothing, the honest conclusion is to report that
  finding rather than keep the component for appearances.

### 4.9 Guardrail Node — structured claim verification

**Scope correction**: number-matching alone is insufficient. An LLM can produce
a factually wrong report without inventing a single digit — by attaching a
correct number to the wrong asset, stating the wrong direction ("volatility
rose" when it fell), or asserting an unsupported cause ("driven by the Fed's
rate decision"). A regex scanning for stray numerals passes all three.

The guardrail therefore verifies **structured claims**, each decomposed into
four fields: `(asset, metric, value, direction)`.

Three checks, in order of cost:

1. **Numeric verification** (deterministic, regex + tolerance match). Every
   figure in the text must match a ground-truth value within 1% relative
   tolerance. Catches fabricated numbers.
2. **Attribution and direction verification** (deterministic). For each
   extracted claim, confirm the value belongs to the named asset and metric,
   and that any directional word (rose/fell/spiked/declined/widened/narrowed)
   agrees with the sign of the actual change in the data — each metric's
   change over `direction_lag_days` (default 20), which the risk snapshot
   must therefore carry alongside the current value. Catches
   misattribution and reversed direction — the two most likely failure modes
   that a numeric check misses.
3. **Causal-claim verification** (deterministic pattern match, not an LLM).

   **Two distinct categories, previously conflated.** The earlier rule resolved
   `investigations.get(sentence.asset)` and failed anything without a match.
   Since only escalated tickers (max 3) get an investigation and portfolio-level
   sentences have no single asset, *every* portfolio paragraph containing
   causal-sounding language failed on every run — with no possible path to
   passing. The self-correction loop would exhaust both retries and render
   permanently flagged. That was a structural defect, not a strict check.

   **Category A — relational claims readable directly from the snapshot.**
   Statements that assert a relationship already present in computed data:
   "diversification benefit fell as pairwise correlations rose," "portfolio
   volatility is dominated by the two largest weights." These need no
   investigation — the correlation matrix and weights are in `RiskSnapshot`.
   Verified by checking that both referenced quantities exist in the snapshot
   and that the stated relationship matches their actual values.

   **Category B — explanatory claims about why something moved.** "The spike
   was driven by X." These require an investigation, and are gated on it:
   ```
   inv = investigations.get(sentence.asset)
   if inv is None:                                → unsupported_causal
   elif not consistent_with(sentence, inv.hypothesis): → unsupported_causal
   elif not cites_evidence(sentence, inv.evidence_chain): → unsupported_causal
   else:                                          → verified
   ```

   Classification is lexical and deterministic: `RELATIONAL` markers ("as",
   "reflecting", "consistent with", "alongside") route to Category A;
   `EXPLANATORY` markers ("due to", "driven by", "because of", "caused by",
   "in response to", "on the back of") route to Category B.

   External-event causation remains impossible in both categories — RiskPilot
   has no news feed, no macro calendar, no filings. "Volatility rose due to the
   Fed's decision" fails regardless of investigation status, because no data
   source in the system could support it.

   **Prompt-side counterpart**: the Commentary Writer is instructed to use
   explanatory language *only* for tickers with an investigation, and relational
   language elsewhere. The guardrail catches violations; the prompt prevents
   most of them. Making the guardrail the sole enforcement mechanism guarantees
   retry churn on every run.

4. **Evidence-chain verification** *(new — the Investigator's own guardrail)*.
   For escalated tickers, every figure the commentary attributes to the
   investigation must appear in that ticker's logged evidence chain. The
   Investigator selects which analyses to run, but it cannot introduce a number
   no tool returned. This is what keeps the amended principle honest: an LLM
   decides *what* to compute; it never produces the values.

**Division of responsibility between the three LLM-adjacent stages** (this was
previously ambiguous):
- **Writer** — produces the draft. LLM.
- **Reviewer** — judges *quality and completeness*: is anything materially
  important missing, is the framing sound. LLM. Subjective by nature.
- **Investigator** — decides *which analyses to run* and forms a hypothesis.
  LLM. This is the only place LLM judgment enters the analytical path.
- **Guardrail** — verifies *factual correspondence to the data and to the
  evidence chain*. **Fully deterministic. No LLM call.** An LLM checking an LLM
  shares failure modes; a third LLM pass would be a second reviewer, not a
  guardrail.

Output: a `GuardrailReport` listing every claim with its verification status;
`passed` only when there are zero unverified numeric claims, zero attribution
or direction errors, zero unsupported causal claims, and zero uncited
evidence-chain references. Failures are rendered, not suppressed — and on
failure the self-correcting loop (§4.6a) returns the specific failed claims to
the writer for up to 2 retries before rendering with flags.

### 4.10 Streamlit Dashboard
- Table/chart of per-asset risk metrics (VaR, volatility).
- Correlation heatmap for the portfolio.
- Backtest results (breach count vs. expected).
- Anomaly flags highlighted visually.
- Generated commentary displayed alongside the numbers, with guardrail status
  (e.g., a small "✓ verified" / "⚠ unverified claim" indicator) and the
  reviewer's verdict ("✓ committed" / "✓ affirmed" / "⚠ disagreement noted",
  with the reviewer's note visible on hover/expand).
- **Investigation panel for escalated tickers**: hypothesis badge
  (idiosyncratic / market-wide / regime-change / data-artifact / inconclusive)
  with confidence, and an expandable **evidence chain** showing each tool call
  in order with its arguments and result. This is the most demonstrable part of
  the system — it makes the agent's reasoning inspectable rather than asking
  the user to trust a paragraph.
- Show `n_iterations` and `terminated_by` so a capped investigation is visibly
  distinct from a concluded one.
- Show retry count when the self-correction loop fired.
- Ticker/portfolio selection controls; refresh button to re-run the pipeline.

### 4.11 Eval Harness *(new, run offline — not part of the live pipeline)*
- A small, separate script (not a LangGraph node) that scores the
  Commentary Writer + Reviewer output using an **LLM-as-Judge** pattern,
  adapted from the FinCom paper's evaluation protocol.
**Case selection methodology** *(must be documented, not ad hoc)*
Hand-picking cases invites selection bias toward the system's known strengths —
a clean, famous volatility spike is easy to write an expected summary for and
easy for the writer to hit. To counter this, the case set is built by a
stated rule rather than by intuition, and the rule is written down in
`eval/README.md`:
- **Stratified sampling, ~18 cases across four strata**: high-volatility
  windows, calm windows, VaR-breach clusters, and *randomly sampled* dates
  drawn with a fixed seed from the full history.
- The random stratum is mandatory. It is the only part of the set not chosen
  by the author, and it is where the score will be honest.
- Include deliberate negative cases (calm periods where the correct output is
  boring) to catch a model that narrates drama regardless of input.
- Write each expected summary **before** looking at system output. Writing it
  afterward turns the eval into a description of what the system already does.

**Judge reliability** *(required — an unvalidated judge score is a vibe)*
- The judge has its own provider and model (§6.1), a different model family
  from the pipeline it scores: a free OpenRouter or Groq model judging the
  Claude-run pipeline. Results record both.
- Score every case with the LLM judge, 3 runs each, and report the mean.
- **Hand-score at least 5 cases yourself, blind to the judge's verdict, and
  report judge-vs-human agreement.** Without this, "14/18" is an unverified
  number produced by the same class of system being evaluated.
- Report inter-run variance on the judge. If the judge flips its own verdict
  across runs on the same output, the rubric is too vague and needs tightening
  before the headline score means anything.

**Reporting**
- Headline: aggregate score with the denominator and the strata breakdown
  (a score driven entirely by the easy strata should be visible as such).
- Alongside it: judge-human agreement rate, reviewer verdict base rates
  (§4.8), and guardrail failure rate.
- **Investigator metrics** *(new — the agentic component must be measured like
  everything else)*:
  - **Tool-call efficiency**: proportion of tool calls whose result changed the
    working hypothesis or confidence. Low efficiency means the agent is
    wandering; report the number either way.
  - **Hypothesis distribution**, including the `inconclusive` rate. An
    investigator that never concludes `inconclusive` is manufacturing
    certainty — that is the same failure mode as a reviewer that never
    affirms, and it is caught the same way: by looking at base rates.
  - **Iteration distribution** and the share terminated by `iteration_cap`
    rather than by concluding.
  - **Hypothesis accuracy on known cases**: for eval cases where the true
    answer is known (March 2020 *is* market-wide; a single-stock earnings gap
    *is* idiosyncratic), report whether the hypothesis was correct. This is the
    only direct measure of whether the Investigator works.
  - **Escalation rate across the eval set** — how many of the 18 cases
    escalated, broken down by trigger path (a/b/c). If this is under ~5, the
    thresholds are too tight and every downstream investigator metric,
    including the ablation, is measuring almost nothing. Report where the
    parameters were tuned to.
  - **Ablation**: score a subset with the Investigator disabled. If commentary
    quality doesn't improve with it on, that is a real and reportable finding —
    and a more interesting thing to discuss than a component you assumed
    helped.
- Keep all scored transcripts, including the failures. Being able to talk
  through a case the system got wrong, and why, is worth more in an interview
  than the score itself.
- Standalone `eval/run_eval.py`; not wired into the Streamlit app for v1.

---

## 5. Suggested Additional Features (optional, pick based on time)

| Feature | Why it's worth considering |
|---|---|
| **Stress testing / scenario analysis** | Apply historical shock scenarios (e.g., 2020 COVID crash, 2022 rate hikes) to the current portfolio — strong interview talking point. |
| **Threshold-based alerting** | Simple rule engine that flags when VaR/vol crosses a configurable limit — mirrors real desk risk-limit monitoring. |
| **PDF report export** | Turn the dashboard snapshot into a shareable PDF — closes the loop from "dashboard" to "report" as the resume bullet claims. |
| **Anomaly history log** | Persist flagged anomalies over time (SQLite is enough) so you can show trend/frequency, not just a point-in-time snapshot. |
| **LangSmith or basic tracing** | Log agent decisions/LLM calls for debugging and to demonstrate observability awareness. |
| **Config-driven portfolio (YAML/JSON)** | Define tickers + weights in a config file rather than hardcoding — cleaner and demo-friendly. |
| **Unit tests for risk math** | A few pytest cases validating VaR/volatility calculations against known values — signals engineering rigor. |

*(Not required for v1 — flagged here so you can slot in 1–2 if time allows.)*

---

## 6. Tech Stack

| Layer | Tool |
|---|---|
| Orchestration | LangGraph (cyclic subgraph, `Send` API for runtime fan-out, checkpointer) |
| Data | `yfinance`, `pandas`, `numpy` |
| Anomaly detection | `scipy` (z-score), `scikit-learn` (Isolation Forest) |
| Backtesting stats | `scipy.stats` (Kupiec test) |
| LLM access | Per use (§6.1): OpenRouter or Groq API (free tiers), or the Claude Code CLI (`claude -p`) on the developer's Claude subscription |
| Dashboard | Streamlit |
| Config | YAML/JSON (optional) |
| Caching/storage | Local parquet/CSV, optional SQLite for history |

### 6.1 LLM providers per use *(added 2026-12-06)*

There is no budget for paid API tiers, so the LLM provider is chosen per use,
in `.env`, with no code change:

| Use | Provider | Why |
|---|---|---|
| **Hosted demo** (anything other people can reach) | OpenRouter or Groq, free tier | Free; no personal credentials behind a public page |
| **Local testing and the eval** (T7.2) | `claude-cli`: the unmodified Claude Code CLI (`claude -p`) on the developer's own Claude subscription | The free tiers are too slow and rate-limited for the eval: OpenRouter's free daily cap stopped a run after 5 calls, and Groq's ~8K tokens/minute is less than one writer call |
| **Eval judge** | Its own provider and model, set separately: a free OpenRouter or Groq model | A different model family from the pipeline it judges |

- **The hosted demo must never use the developer's Claude login.** A Claude
  subscription is for its owner's own use, never for requests from other
  people. A hosted deployment sets `RISKPILOT_HOSTED=1`, which makes the
  pipeline refuse `claude-cli`, and the host has no `claude` CLI installed
  or logged in. On free limits it should show stored results from earlier
  runs rather than let every visitor trigger fresh LLM calls.
- Claude CLI calls run with every tool off, from an empty directory so no
  project instructions load, and never with an API key: they count against
  the subscription's usage limits, like any other use of it.
- Eval results describe the Claude configuration, not the free model the
  hosted demo runs. Every report names the provider and model behind its
  numbers (Known limitation 13).

---

## 7. Non-Functional Requirements

- **Reproducibility**: pipeline runs end-to-end with a single command/script.
- **Config over hardcoding**: tickers, thresholds, lookback windows should be
  adjustable without editing core logic.
- **Graceful degradation**: a failed data pull or LLM call shouldn't crash the
  whole pipeline — log and continue where possible. A missing portfolio
  holding is the one case where continuing isn't possible without silently
  renormalizing weights; the run stops with a clear error instead (§4.1).
- **Explainability**: every risk number and anomaly flag shown on the
  dashboard should be traceable back to the data that produced it.

### 7.1 Latency and cost budget *(previously unspecified)*

Worst-case LLM call count on a single run:

| Stage | Calls | Notes |
|---|---|---|
| Investigations | ≤ 18 | 3 tickers × 6 iterations, parallel via `Send` |
| Commentary writer | 1 | |
| Reviewer | 1 | |
| Self-correction | ≤ 4 | 2 retries × (writer + reviewer) |
| **Total worst case** | **≤ 24** | |

Because investigations fan out in parallel, **wall-clock** is roughly 6
sequential rounds plus 5 more calls, not 24 serial round-trips.

**Targets** (measure these; don't assume them):

| Path | P50 | P99 |
|---|---|---|
| No escalation (metrics + writer + reviewer) | ≤ 15 s | ≤ 30 s |
| 1 escalation | ≤ 35 s | ≤ 75 s |
| 3 escalations, 1 correction retry | ≤ 60 s | ≤ 120 s |

**Consequences for the dashboard**, which must be designed around these numbers
rather than assuming near-instant refresh:
- Render deterministic results (risk table, heatmap, backtest) **before** LLM
  stages complete. The numbers are the product; commentary is the wrapper, and
  the user shouldn't stare at a spinner while an agent thinks.
- Stream per-stage progress ("investigating NVDA — 3 of 6 tools called"), not a
  single opaque spinner.
- Per-investigation timeout of 60 s; whole-run budget of 180 s, after which
  remaining LLM stages are abandoned and the run renders with metrics only.
- The **Run** button must be explicit — never re-invoke the graph on widget
  interaction. A Streamlit rerun that silently costs 24 LLM calls is a bug with
  a bill attached.

Log per-stage latency and token counts on every run so the eval can report
actual distributions rather than these estimates.

---

## 8. Milestones and true dependency graph

The previous numbering implied a strictly sequential build. It isn't — several
milestones are independent and were being blocked for no reason. Actual
dependencies:

```
M1 Foundation (models, config, data adapter, returns)
   │
   ├──────────────┬──────────────────────┐
   │              │                      │
M2 Single-asset  M2b Minimal dashboard   │  (unblocks visual feedback early)
   risk math     (renders M2 output)     │
   │                                     │
   ├──────────────┬──────────────────────┘
   │              │
M3 Portfolio     M4 Backtesting          ← INDEPENDENT of each other
   risk          (rolling VaR, Kupiec,     both depend only on M2
   (hist. sim.)   Christoffersen)
   │              │
   │           M5 Anomaly detection      ← INDEPENDENT of M3 and M4
   │              (z-score, iforest,        depends only on M2
   │               agreement logic)
   └──────┬───────┴──────┐
          │              │
      M6 Graph assembly + conditional routers
          │                (needs M4 + M5 outputs to route on)
          │
          ├──────────────────────┬──────────────┐
          │                      │              │
     M7 Investigator TOOLS   M8 Commentary   M9 Guardrail
        (8 deterministic        Writer          (deterministic)
         diagnostic fns)        (LLM)           testable against
         + tests                                fabricated text —
          │                     │               no LLM needed
     M7b Investigator LOOP      │               │
        (cyclic subgraph,       │               │
         ReAct, bounds,         │               │
         Send fan-out)          │               │
          │                     │               │
          └──────────┬──────────┴───────────────┘
                     │
                M10 Reviewer agent
                     │
                M10b Self-correction cycle (guardrail → writer)
                     │
                     ├──────────────┐
                     │              │
                M11 Dashboard   M12 Eval harness   ← INDEPENDENT
                    polish          (+ investigator
                    (+ evidence      metrics,
                     chain panel)    ablation)
                     │              │
                     └──────┬───────┘
                            │
                       M13 (optional) Section 5 extras
```

**Split M7 deliberately.** Build the eight diagnostic tools as plain, tested
functions *before* wrapping them in a ReAct loop. Debugging an agent loop and
an untested tool at the same time is how you lose a weekend — if the loop
misbehaves you want to already know the tools are correct.

**Parallelizable groups**: (M3, M4, M5), (M7, M8, M9), (M11, M12). If you're
working solo, this tells you what to switch to when you're stuck rather than
what to wait on.

**Critical path**: M1 → M2 → M4/M5 → M6 → M7/M7b → M8 → M12.

**Scope realism note**: this is a genuinely large scope for a portfolio project
with no auth, no persistence, and no deployment. The Investigator adds real
work — 8 tools, a cyclic subgraph, fan-out, bounds, and its own metrics.

If time runs short, cut in this order:
1. Section 5 extras
2. Dashboard polish (keep the evidence-chain panel — it's the demo)
3. Variance-covariance comparison figure
4. Self-correction cycle (M10b)
5. Reviewer agent (M10) — the Investigator is the stronger component; if only
   one LLM-judgment piece survives, keep this one
6. Trim the toolbox from 8 tools to 4 — the loop is the point, not breadth

Do **not** cut: the Investigator loop, the guardrail, or the eval harness.
Those three are what make this defensible rather than impressive-sounding.

---

## 9. Success Criteria

- Running the pipeline on a configurable list of tickers produces, without
  manual intervention: risk metrics, a backtest result, anomaly flags, and
  LLM-generated commentary — visible in the dashboard.
- Branch selection is determined by upstream computed values, not config, and
  the routing rules are documented and unit-tested.
- **Escalation actually fires**: at least 5 of the 18 eval cases escalate. An
  Investigator that rarely runs makes the ablation meaningless.
- **At least one escalation across the eval set is triggered by the
  isolation-forest path (b)** — proof the multivariate detector can
  independently cause an investigation rather than only riding along.
- **The Investigator completes a multi-step investigation whose tool sequence
  differs across tickers and cannot be predicted from config** — demonstrable
  by showing two escalated tickers with different evidence chains from the same
  run. This is the concrete proof that the cycle is doing work.
- The Investigator respects its iteration cap under an adversarial case
  (a deliberately ambiguous ticker) and terminates cleanly with
  `terminated_by: iteration_cap`, never a crash or an unbounded loop.
- The Investigator concludes `inconclusive` at least once across the eval set
  — evidence it isn't manufacturing certainty to fill the schema.
- Tool-call efficiency and hypothesis accuracy are reported, and an ablation
  run with the Investigator disabled is included for comparison.
- Single-asset and portfolio VaR use a consistent estimation method; where the
  parametric comparison figure diverges, you can explain why.
- The guardrail catches all three planted failure types: a fabricated number, a
  correct number attributed to the wrong asset, and a reversed direction claim.
- **Reviewer effectiveness is measured, not asserted**: verdict base rates
  reported, planted-error catch rate reported, and correlation with guardrail
  failures reported. A finding of "the reviewer adds little" is an acceptable
  and honest outcome.
- The eval harness reports a score with strata breakdown **and** judge-human
  agreement on a hand-scored subset.
- **No lookahead bias in the backtest**, verified by a dedicated test.
- You can explain *why* each design choice was made, including the ones that
  cut against the project: why historical simulation over variance-covariance,
  why Kupiec is reported with a low-power caveat, why routing is rule-based
  rather than LLM-driven, why the guardrail contains no LLM call.

---

## 10. Known limitations

State these before an interviewer finds them. Naming a limitation you designed
around is a stronger signal than a clean-looking system with hidden holes.

1. **Kupiec has weak power at this sample size.** ~500 observations yields ~25
   expected breaches; the test frequently fails to reject miscalibrated models.
   Reported with a caveat and a three-state outcome, and never used alone to
   drive escalation. A longer backtest window would be the real fix.
2. **Two different senses of "agentic" — don't conflate them.** Routing (§4.4)
   is deterministic rule-based branching. The Investigator (§4.6) is a genuine
   ReAct agent with a runtime-determined tool sequence. Be precise about which
   one you're describing.
3. **Historical simulation assumes current weights held throughout history**
   and that the past distribution is representative of the future. Not
   assumption-free — differently assumed than the parametric method.
4. **Isolation forest on a few hundred daily observations is a small sample**
   for a tree ensemble, and results are sensitive to `contamination`. Treated
   as a secondary signal, with a documented sensitivity check.
5. **The system has no external causal data.** No news, no macro calendar, no
   filings. The Investigator produces *data-grounded attribution*
   (idiosyncratic vs. market-wide, confirmed by volume and peer correlation),
   which is genuine but limited: it can establish that a move was
   stock-specific without ever knowing the company announced anything. Claims
   about external events remain unsupported by construction.
6. **The Investigator's hypothesis space is fixed and coarse.** Five categories
   chosen in advance. Real causes don't partition that cleanly, and a move can
   be both idiosyncratic and a regime change.
7. **The Investigator adds nondeterminism to the analytical path**, not just
   the narration layer. Mitigated — every tool is deterministic and every claim
   must trace to a logged tool result — but two runs on identical data can
   investigate differently and reach different confidence. Ablation results
   are reported so the reader can judge whether it earns its cost.
8. **Escalation thresholds are tuned, not derived.** The 0.5% isolation
   percentile, the 1.5× breach multiple, and `max_investigations=3` are chosen
   to make the Investigator fire often enough to be useful and rarely enough to
   be affordable. They are operational parameters, not statistically motivated
   ones, and the tuning process is documented in the eval README.
9. **Context tickers are unvalidated.** Benchmark and peer data is fetched but
   not backtested, anomaly-scanned, or quality-gated the way portfolio tickers
   are. A stale peer series would silently weaken `check_peer_correlation`
   without tripping any check.
10. **The guardrail cannot verify subjective framing.** It checks numbers,
   attribution, direction, and causal language. A report that is factually
   correct but misleadingly emphasised will pass.
11. **Eval judge is an LLM judging an LLM.** It is a different model family
   from the pipeline (a free OpenRouter or Groq model judging Claude), which
   reduces correlated blind spots, but it is also the weaker model judging
   the stronger one. Mitigated by human agreement checking on a subset, not
   eliminated.
12. **Not investment advice and not a production risk system.** No intraday
   data, no derivatives, no liquidity or counterparty risk, no regulatory
   capital methodology.
13. **The eval measures a different model from the hosted demo.** The eval
   runs the pipeline on Claude (the developer's subscription), and the hosted
   demo runs a free OpenRouter or Groq model, so the eval's scores say
   nothing direct about the demo's commentary. The Claude CLI also has no
   temperature setting, so eval runs vary more than the 0.2 the HTTP
   providers use; inter-run variance is reported.
