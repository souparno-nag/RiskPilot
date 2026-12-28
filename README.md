# RiskPilot

A LangGraph risk-reporting pipeline for an equity portfolio. It runs from
market data through deterministic risk math, a VaR backtest and anomaly
detection, to an LLM investigator for escalated tickers. Then come
commentary, review and a deterministic guardrail, and finally a Streamlit
dashboard.

## What it does

Given a portfolio (`config/portfolio.yaml`) and a date, RiskPilot:

1. **Fetches daily prices and volume** for the holdings and for context
   tickers (a benchmark and each holding's peers), from yfinance with a local
   parquet cache. A stale, frozen or missing holding triggers one refetch
   that bypasses the cache. If a holding is still missing after it, the run
   stops with a clear error instead of reweighting the portfolio.
2. **Computes risk** for each asset and for the portfolio: historical VaR
   (95% and 99%), annualised volatility, correlation, and the
   diversification benefit. Variance-covariance VaR is shown only as a
   comparison figure.
3. **Backtests VaR out of sample**, with the Kupiec test (breach count) and
   the Christoffersen test (breach clustering). Each holding gets one of
   three outcomes: calibrated, miscalibrated or inconclusive.
4. **Detects anomalies** with z-scores, and adds an isolation forest when the
   data is fat-tailed or VaR is miscalibrated. A deterministic router makes
   that choice. The two detectors' outputs are merged, with agreement
   tracked.
5. **Escalates at most 3 tickers** by a fixed rule: a recent high-severity
   anomaly, an extreme isolation-forest score, or a failed backtest. The
   backtest result sets priority; it is not a precondition.
6. **Investigates each escalated ticker** with a ReAct agent. An LLM picks
   which of eight deterministic diagnostic tools to run (benchmark
   comparison, peer correlation, volume profile, historical analogs and so
   on). After each result it updates its hypothesis. It stops when it
   concludes, or after at most 6 iterations. The hypotheses are
   `idiosyncratic`, `market_wide`, `regime_change`, `data_artifact` and
   `inconclusive`.
7. **Writes commentary** (LLM), which a **reviewer** (LLM) answers with
   *disagree*, *commit* or *affirm*. A **guardrail** with no LLM then checks
   every figure, attribution, direction and causal claim against the
   computed state. A failed check goes back to the writer with the failed
   claims, at most twice. After that the text renders flagged.
8. **Renders everything** in a dashboard: metrics, backtest, anomalies, the
   evidence chain of every investigation, and the checked commentary.

**No LLM ever produces a number.** Every figure comes from pure Python. The
investigator only chooses which tools to run and with which ticker, date and
window, and every figure it cites traces to a logged tool result.

## Architecture

```
START → fetch_data ─► data_quality_router ── stale/missing: refetch once (bypass cache)
                          │ ok                still missing after it: abort_run → END
                    compute_risk ─► backtest_var
                                       │
                              anomaly_method_router        (deterministic)
                              │ zscore          │ both
                           zscore        zscore ∥ iforest  (parallel)
                              └──► merge_anomalies ◄──┘
                                         │
                                 select_escalations        (rank, cap at 3)
                                         │
                                escalation_router ── none ──────────────┐
                                         │ one Send per ticker (≤ 3)     │
                  ┌──────────────────────┼──────────────────────┐        │
            ╔═════▼═════════╗     ╔══════▼════════╗     ╔═══════▼═══════╗│
            ║ investigator  ║     ║ investigator  ║     ║ investigator  ║│
            ║  LLM ⇄ tools  ║     ║  LLM ⇄ tools  ║     ║  LLM ⇄ tools  ║│
            ║  ≤ 6 iters    ║     ║  ≤ 6 iters    ║     ║  ≤ 6 iters    ║│
            ╚═════╤═════════╝     ╚══════╤════════╝     ╚═══════╤═══════╝│
                  └──────────────────────┼──────────────────────┘        │
                                         ▼◄──────────────────────────────┘
                                 write_commentary   (LLM) ◄──────────┐
                                         │                           │
                                 review_commentary  (LLM: disagree / │ failed claims,
                                         │           commit / affirm)│ at most 2 rounds
                                 guardrail_check    (deterministic) ─┘
                                         │ passed, or flagged after 2 rounds
                                        END → dashboard
```

The investigator loop is the only place an LLM enters the analytical path.
LangGraph does work here that a plain DAG can't:

- **cycles:** investigator ⇄ tools, and guardrail → writer;
- **runtime fan-out:** the number of `Send` branches is known only after
  escalation;
- **reducers:** each investigator turn sees the whole evidence log so far.

The routers are rule-based on purpose.

Code is layered, and dependencies point down only:

| Layer | Contents | Rule |
|---|---|---|
| `app/` | Streamlit dashboard | Renders state; no business logic |
| `graph/` | State, nodes, routers, investigator subgraph, graph assembly, streaming | LangGraph wiring |
| `agents/`, `prompts/` | Writer, reviewer, investigator prompts and parsing | LLM calls go through the adapter |
| `core/` | Returns, risk, backtest, anomaly, escalation, the 8 diagnostic tools, guardrail | Pure functions: no I/O, never imports `graph/` or `adapters/` |
| `adapters/` | Market data + cache, config loader, LLM client, run and log stores | The only code that touches network or disk |

The full contract is in `specs/`: requirements (`requirements.md`), design
(`design.md`: data models §8, state §9, algorithms §10–12) and the task
list (`tasks.md`).

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then choose a provider and fill in its settings
```

The LLM provider is chosen per use in `.env` (design §12.1):

- `LLM_PROVIDER` sets the pipeline provider: `openrouter`, `groq` or
  `claude-cli`. Each provider has its own model variable
  (`OPENROUTER_MODEL`, `GROQ_MODEL`, `CLAUDE_CLI_MODEL`), and the HTTP
  providers have their own key (`OPENROUTER_API_KEY`, `GROQ_API_KEY`).
- `JUDGE_PROVIDER` + `JUDGE_MODEL` set the eval judge. There is no fallback
  to the pipeline's settings.
- `claude-cli` runs your own `claude -p` on your Claude subscription and is
  for local use only. A hosted deployment must set `RISKPILOT_HOSTED=1`,
  which refuses `claude-cli`, and must use a free OpenRouter or Groq model.

The portfolio, thresholds and tickers are in `config/portfolio.yaml` and
`config/thresholds.yaml` (design §16). They are checked at load time, and
every problem found is listed in one error.

## Running

**Dashboard:**

```bash
streamlit run app/dashboard.py
```

Pick a date and press Run. The deterministic panels appear first. Then
investigation progress streams in, and the commentary arrives last. A local
run uses the `.env` provider under a 180 s whole-run budget. No LLM stage
starts after the budget runs out, and the dashboard says where it ran out.
A run with checked commentary is saved to `runs/`.

**Hosted mode** (`RISKPILOT_HOSTED=1`) builds no LLM client at all. It shows
live deterministic metrics and the latest stored run from `runs/`, named
with its provider and model. Visitors never trigger LLM calls.

**Headless, deterministic part only** (no LLM; stops after escalation):

```bash
python -m riskpilot.graph.build --as-of 2020-03-20
```

**Smoke and timing scripts.** Each is a free dry run by default and calls
the model only with `--live`:

```bash
python eval/investigator_smoke.py --as-of 2020-03-20
python eval/commentary_smoke.py --as-of 2020-03-20
python eval/planted_errors.py --as-of 2020-03-20
python eval/timed_run.py --as-of 2020-03-20
```

**Eval** (dry run by default; see `eval/README.md` for the protocol):

```bash
python eval/run_eval.py                    # dry run: no LLM call
python eval/run_eval.py --live --ablation  # full run + Investigator-off ablation
python eval/run_eval.py --report RUN_ID    # rebuild a run's results, no LLM call
```

## Tests

```bash
.venv/bin/pytest
```

The tests run offline: the LLM, market data, HTTP and subprocesses are all
faked.

## Eval results

The results below are from **run `20261206T092808Z`** (2026-12-06), the
pre-registered first run. The full output is in
`eval/results_20261206T092808Z.json`, and the analysis is under T7.2 in
`specs/tasks.md`.

> **The commentary writer was changed after this run,** based on its
> analysis (below), and re-run as a post-hoc **v2** (run
> `20261226T205833Z`, [below](#post-hoc-v2-after-the-writer-fix)): **6/18**
> against this run's 3.67/18, then as **v3**: **10/18**. Both are tuned on
> the same cases. This run stays the pre-registered headline.

**Setup.** 18 cases on the same five-stock portfolio (AAPL, MSFT, NVDA, JPM,
XOM; 504-day lookback), in four strata. The strata and selection rules were
written before any case was picked, and every expected summary was written
before the first run (`eval/README.md`).

- **Pipeline:** `claude-cli` with `claude-sonnet-5-5`.
- **Judge:** Groq `openai/gpt-oss-120b`, a different model family. It used a
  binary rubric and judged each case 3 times; a case's score is the mean.
- These figures describe that Claude configuration, **not** the free model
  the hosted demo runs (Known limitation 13).

### Headline and strata

| | Score | Cases most verdicts passed |
|---|---|---|
| **All cases** | **3.67 / 18 (0.20)** | 4 / 18 |
| `high_vol` (5, chosen: stress with a public cause) | 1.67 / 5 | |
| `calm` (4, chosen: negative cases) | 0.33 / 4 | |
| `breach_cluster` (4, chosen by a backtest-scan rule) | 0.67 / 4 | |
| `random` (5, drawn with `random.Random(42)`) | 1.00 / 5 | |

### Judge reliability

- **Judge-human agreement: 4/6.** The 6 cases were drawn by
  `random.Random(42)`. Both disagreements are calm-style cases
  (`random_seed42_02`, `_05`) where the human passed the commentary and the
  judge failed it, reading old anomalies as recent. Two caveats belong with
  this figure:
  - **Not blind.** The harness printed every verdict during the run, so the
    owner saw them before scoring. The harness has since been fixed.
  - **Not independent.** The owner scored after reading a second scoring by
    the assistant (Claude), and agreed with it on all 6 cases.
- **Inter-run variance:** the mean variance of the 3 verdicts is 0.037. 15
  of 18 cases were unanimous; 3 flipped (`high_vol_2023_05_nvda_jump`,
  `calm_2023_12`, `breach_cluster_2015_09`).

### Investigator

| Metric | Value |
|---|---|
| Cases escalated | 11 / 18. Tickers by path: (a) high-severity anomaly 19, (b) isolation-forest extreme 1, (c) backtest failure 1 |
| Investigations | 21, all concluded (cap rate 0) |
| **Hypothesis accuracy, known-answer cases** | **17 / 17 strict**: market-wide 14/14, idiosyncratic 3/3; 0 wrong, 0 inconclusive. One path-(c) item is unscored by the pre-registered rule (NVDA, `random_seed42_01`, inconclusive) |
| Hypothesis distribution | market_wide 71%, idiosyncratic 19%, **inconclusive 9.5%**, regime_change 0, data_artifact 0 |
| Mean iterations | 3.81 (range 3–5, cap 6) |
| Tool-call efficiency | 0.525 (42 of 80 calls moved the hypothesis) |
| **Ablation, Investigator off** | **1 / 11** vs 3.33 / 11 on, over the 11 escalated cases |

With the Investigator on, the passes are the cases where the moving
ticker itself was investigated: `high_vol_2018_11_nvda_gap` 3/3,
`random_seed42_03` 3/3, `high_vol_2023_05_nvda_jump` 2/3. With it off, only
`random_seed42_03` passes.

### Reviewer and guardrail

| Metric | Value |
|---|---|
| Reviewer verdicts (39 reviews; every correction round reviews a fresh draft) | disagree 36%, commit 64%, **affirm 0%** |
| Commit observations, audited | 19 / 25 substantive, 6 restatements (labelled by the assistant, not a person) |
| Reviewer–guardrail correlation | φ = −0.003 (disagreements don't track guardrail failures) |
| Planted-error catch rate | 10/10 caught, 9/10 fixed, 0/2 false alarms. Source: T6.3, on the free model `nvidia/nemotron-3-ultra-550b-a55b:free`, not rerun in this eval |
| Guardrail failure rate | 2 / 18 (`calm_2017_11`, `breach_cluster_2015_09`), rendered flagged |
| Anomaly router | `both` on 15/18 at `fat_tail_kurtosis` 25. In-sample: the threshold was tuned on this set |

The reviewer never affirmed. Like an investigator that is never
inconclusive, that is a warning sign: the reviewer looks like it always
finds something to add.

### Why the headline is low

The analysis of this run puts most of the low score on the **writer, not
the analytics**:

1. **The writer left out the recent move** in about 8 cases. Every section
   followed one template: volatility, backtest, then a boilerplate kurtosis
   sentence. The latest return or recent anomalies appeared only for an
   investigated ticker. The reviewer flagged the omission repeatedly, but
   each correction round dropped the fix again.
2. **Old anomalies read as recent on calm days** (calm stratum 0.33/4).
   The writer quoted each holding's most severe anomaly from the whole
   two-year window, sometimes without a date, and the judge took it as
   current.
3. **Some expected texts were at fault.** `high_vol_2018_02` required
   "portfolio VaR rises", but the window-level figure fell. The
   breach-cluster cases asked for a 20-day statistic the writer only had for
   investigated tickers.
4. **The Investigator was not the problem:** 17/17 on known answers, and
   the ablation shows it raises the score from 1 to 3.33 of 11.

**What changed after the run.** These changes are based on the analysis
above and have **not yet been evaluated**:

- The writer's data now splits anomalies into recent ones and older, dated
  ones.
- The prompt leads with the recent move, treats older anomalies as history,
  and uses the kurtosis sentence only where kurtosis stands out.
- A correction round now passes the reviewer's accepted observation back to
  the writer.

### Post-hoc v2, after the writer fix

**Run `20261226T205833Z`** (2026-12-26), at commit `e5bf10d`: the writer
changes above, plus two guardrail fixes and one correction-round change
made between the runs (tasks T6.5 and the T7.1 follow-ups). Same 18 cases,
same pipeline (`claude-cli`, `claude-sonnet-5-5`) and same judge. Full
output: `eval/results_20261226T205833Z.json`; per-case comparison under
T7.2 in `specs/tasks.md`.

| | v1 (`20261206T092808Z`, headline) | v2 (post-hoc) |
|---|---|---|
| **All cases** | 3.67 / 18 | **6.00 / 18** |
| Cases most verdicts passed | 4 / 18 | 6 / 18 |
| `high_vol` / `calm` / `breach_cluster` / `random` | 1.67 / 0.33 / 0.67 / 1.00 | 2.00 / 0.67 / 1.33 / 2.00 |
| Ablation, Investigator off vs on (11 escalated cases) | 1.00 vs 3.33 | 3.67 vs 4.33 |
| Hypothesis accuracy, known answers | 17 / 17 | 17 / 17 |
| Reviewer: disagree / commit / affirm | 36% / 64% / 0% | 26% / 46% / 29% |
| Guardrail failure rate | 2 / 18 | 4 / 18 (all false rejects, see below) |
| Judge: unanimous cases, mean variance | 15 / 18, 0.037 | 14 / 18, 0.049 |

What it shows:

- **The writer fix worked where it was aimed.** Sections now lead with the
  recent move, and every stratum improved. The reviewer now affirms 29% of
  drafts instead of never, consistent with drafts that are more complete.
- **The Investigator's measured lift shrank, from +2.33 to +0.67 of 11.**
  The fixed writer now describes a move relationally even when nobody
  investigated it. So much of v1's ablation gap measured the writer's
  omissions, not what the Investigator adds. Its own accuracy is unchanged
  at 17/17. Its effect on commentary that a judge scores is small on this
  set, and the set is too small to be sure of it either way.
- **All four guardrail failures were false rejects.** Three came from
  holding-pair names such as `JPM-XOM` read as outside names, and one from
  "a sharp rise in correlation" tied to the wrong metric. Both are fixed
  after the run (`af11fec`); replayed offline, all four texts pass.
- **What still fails:**
  - `high_vol_2018_02`: its expected text is at fault (finding 3 above).
  - `high_vol_2023_05`: the judge read NVDA's window-level breach count as
    contradicting the "not a VaR breach" must-not, an ambiguity in the
    expected text.
  - `high_vol_2025_04` and `random_seed42_01`: holdings that fell sharply
    without crossing the anomaly threshold were called "unremarkable". That
    phrase came from the writer prompt, which was changed after the run
    (`af11fec`), not re-run.
  - Most calm cases still fail.

**Caveats.**
- v2 is post-hoc on the same 18 cases the analysis came from. That favours
  it, so it overstates how the change would do on new cases.
- The hand-scoring check wasn't repeated for v2.
- The fixes after v2 (`af11fec`) have not been evaluated. Tuning again
  against these 18 cases would turn them into a training set. An honest
  next measurement needs new cases, chosen by the same written rules.

### Post-hoc v3

**Run `20261228T025002Z`** (commit `aee4fdf`). After v2 the writer was also
given recent context: volatility level against the stock's own history,
large recent falls, bunched breaches and the market's direction. Same cases,
models and judge.

| | v1 (headline) | v2 | v3 |
|---|---|---|---|
| **All cases** | 3.67 / 18 | 6.00 / 18 | **10.00 / 18** |
| `high_vol` / `calm` / `breach_cluster` / `random` | 1.67 / 0.33 / 0.67 / 1.00 | 2.00 / 0.67 / 1.33 / 2.00 | 2.00 / 2.33 / 1.67 / 4.00 |
| Ablation, off vs on (11 cases) | 1.00 vs 3.33 | 3.67 vs 4.33 | 5.00 vs 5.67 |
| Hypothesis accuracy | 17 / 17 | 17 / 17 | 16 / 17 |
| Reviewer affirm rate | 0% | 29% | 58% |
| Guardrail failures | 2 / 18 | 4 / 18 | 2 / 18 |

**Read v3 as fit to these cases, not as measured quality.** Each round of
changes came from studying the failures on the same 18 cases, so the rise
from 3.67 to 10 says little about new ones. Measuring that needs new cases
drawn by the same written rules, which has not been done.

The ceiling on these cases is **at most 17 / 18**: `high_vol_2018_02`
expects portfolio VaR to rise, and in the data it fell. The other cases
still failing mostly expect wording or facts the commentary did not give,
such as large losses on every holding or very low portfolio volatility.

## Isolation-forest contamination: sensitivity check

`contamination` *is* the isolation forest's flag rate: at C = 0.02 it flags
~2% of the window's days whether the market was in turmoil or asleep. So it
was chosen from evidence rather than defaulted (Design §10.4). Run on
2026-12-05 with real data, the five holdings (AAPL, MSFT, NVDA, JPM, XOM), a
504-day window, `random_state=42` and z-threshold 3.0:

```bash
.venv/bin/python eval/contamination_sensitivity.py
```

| Window (as_of) | C | Forest flags (per ticker) | Also z-score | Forest only | In last 20d | C=0.01 flags kept |
|---|---|---|---|---|---|---|
| March 2020, turbulent (2020-03-20) | 0.01 | 30 (6.0) | 27 (90%) | 3 | 23 (77%) | 30/30 |
| March 2020, turbulent (2020-03-20) | **0.02** | 55 (11.0) | 47 (85%) | 8 | 39 (71%) | 30/30 |
| March 2020, turbulent (2020-03-20) | 0.05 | 130 (26.0) | 85 (65%) | 45 | 63 (48%) | 30/30 |
| mid-2017, calm (2017-06-30) | 0.01 | 30 (6.0) | 28 (93%) | 2 | 0 (0%) | 30/30 |
| mid-2017, calm (2017-06-30) | **0.02** | 55 (11.0) | 46 (84%) | 9 | 0 (0%) | 30/30 |
| mid-2017, calm (2017-06-30) | 0.05 | 130 (26.0) | 63 (48%) | 67 | 4 (3%) | 30/30 |

Columns are summed over the holdings. *Also z-score* is forest flags on a
ticker-day the z-score detector also flagged (they merge as `both`).
*Forest only* is the rest: the forest's unique contribution, clamped to
`low` severity. *In last 20d* counts flags in the window's last 20 trading
days, which for March 2020 is the crash (2020-02-24 → 2020-03-20). A uniform
spread would put about 4% there. *C=0.01 flags kept* shows the sets nest:
with a fixed `random_state` the trees don't depend on C, only the cut-off
does. The windows are 2018-03-21 → 2020-03-20 and 2015-07-02 → 2017-06-30.
For reference, the z-score detector flagged 153 ticker-days in the
turbulent window (71 of its records in the crash) and 120 in the calm one
(2 in its last 20 days).

**What it shows**

- **The count doesn't move with the market.** Both windows get exactly 30,
  55 and 130 flags. The forest can't say "this window was turbulent"; only
  *where* the flags land carries information.
- **Where they land does.** In March 2020, 71–77% of the flags at C ≤ 0.02
  fall in the 20 crash days. In mid-2017 none do (0 of 55). That window's
  C = 0.02 flags cluster on its own episodes: August 2015 (11), January–
  February 2016 (6), June 2016 (4, the Brexit vote) and November 2016 (6, the
  US election), with the rest spread thinly.
- **C = 0.01 makes the forest almost redundant.** 90%+ of its flags are days
  the z-score already caught; only 2–3 forest-only flags per window.
- **C = 0.05 is mostly noise.** Forest-only flags jump to 45 (turbulent) and
  67 (calm), and in the calm window over half the forest's flags are
  forest-only. Those are low-evidence flags the writer and dashboard would
  have to wade through. Its crash share falls to 48%.

**Choice: C = 0.02** (`config/thresholds.yaml`). It nearly doubles the
crash-day coverage of C = 0.01 (39 vs 23 of the 100 crash ticker-days)
while keeping forest-only flags to 8–9 per two-year window, about two per
ticker. It sits well above escalation path (b)'s 0.5% percentile, so routine
forest flags never escalate on their own (Design §11.3).

**Caveats.** This is one turbulent and one calm window on five large-cap
stocks. A few hundred daily rows is a small sample for a tree ensemble,
which is why forest output is a secondary signal (Design §10.4). Re-run the
script if the holdings or lookback change.

## Design decisions

Each row has the choice made, the alternative it rejected, and why. Design
§6 and the sections cited hold the long form.

| Decision | Chosen | Rejected alternative | Why |
|---|---|---|---|
| Where the LLM sits | It selects deterministic tools and forms a hypothesis; **no LLM produces a number** | The LLM reads a data summary and writes figures and causes | Every figure traces to a logged tool result, so the guardrail can verify it |
| Returns | Log returns | Simple returns | Time-additive; standard for √252 volatility scaling |
| Single-asset VaR | Historical (empirical percentile) | Parametric normal | Market returns have fat tails; the empirical percentile assumes no distribution |
| Portfolio VaR | Historical simulation: today's weights applied to past returns | Variance-covariance as the main figure | It is consistent with the single-asset method. Var-cov assumes the joint normality historical VaR exists to avoid. It is kept as a comparison figure, since a gap between the two is informative |
| Backtest | Rolling out-of-sample VaR against realised returns | In-sample VaR | An in-sample backtest is circular and always passes |
| Calibration test | Kupiec **+ Christoffersen** | Kupiec alone | Kupiec tests only the breach count. A model whose breaches come in bursts passes it |
| Calibration output | Three states: calibrated / miscalibrated / **inconclusive** | Pass / fail | Kupiec has weak power at n ≈ 500, and a binary badge claims more confidence than the test supports |
| Anomaly routing | A rule-based router: z-score alone, or z-score + isolation forest when tails are fat or VaR is miscalibrated | An LLM picks the method | A few comparisons decide this reliably. An LLM would add latency, cost, nondeterminism and a new failure mode for no gain |
| Router branches | `zscore` or `both` | An `iforest`-only default (an earlier draft) | Z-score is the method that depends on normality. So fat tails call for running the forest *beside* it, not instead of it |
| Forest `contamination` | 0.02, chosen from the sensitivity check above | Library default / an unchecked guess | Contamination *is* the flag rate. 0.01 makes the forest redundant, and 0.05 is mostly noise |
| Escalation rule | OR-gated on the anomaly signal; backtest evidence sets **priority** | An AND-gate: anomaly **and** a failed backtest | A one-day anomaly rarely moves a ~500-day backtest, so the AND-gate almost never fired. Forest-only anomalies are capped at low severity, so under it they could never escalate (requirements §4.5a) |
| Investigation | A cyclic ReAct subgraph (LLM ⇄ 8 tools; at most 6 iterations; no repeated calls) | A fixed tool sequence, or one LLM call over all the data | The next useful question depends on the last answer. The step count and tool order are known only at run time |
| Fan-out | One LangGraph `Send` per escalated ticker, at most 3, in parallel | A sequential loop over tickers | N is known only after escalation, and parallel branches keep wall-clock time near one investigation's |
| Tool arguments | The LLM supplies only `ticker`, `date` and `window`; data is injected from state | The LLM passes data or values to tools | The LLM can't feed a number into a computation |
| Hypotheses | Five fixed categories, `inconclusive` included | Free-text causes | They are scoreable against known answers, and "I don't know" is an allowed answer, not a failure to hide |
| Reviewer | **Three** verdicts: disagree / commit / affirm | Disagree-or-commit's two (FinCom, arXiv:2606.00939) | With only two, a reviewer of a fine draft must invent dissent or padding |
| Guardrail | **Fully deterministic**, structured claim checks | A second LLM call | An LLM checking an LLM shares its failure modes. That would be a second reviewer, not a guardrail |
| Guardrail scope | Asset, metric, value, direction, causal language and evidence citations | Matching numbers only | Number matching passes misattribution, a reversed direction and invented causes, the likeliest failures |
| Failed guardrail | Back to the writer with the failed claims, at most 2 rounds, then render **flagged** | Drop the text, or render it unmarked | A failure is shown, never swallowed |
| State | One typed `RiskPilotState` with reducers | Ad-hoc dicts per node | LangGraph merges partial state, and typing catches key typos |
| Dashboard | Streams deterministic panels first, LLM stages as they finish, under a 180 s budget | Wait for the whole run | LLM stages take tens of seconds, and the metrics are ready in a few |
| LLM provider | Chosen per use in `.env`: free OpenRouter/Groq for the hosted demo, the developer's `claude-cli` for local runs and the eval, a separate free judge | One provider for everything | There is no paid tier. The free tiers are too rate-limited for the eval, and a personal subscription must never serve other people |
| Hosted demo | Live deterministic metrics + the latest **stored** run; no LLM client | Fresh LLM calls per visitor | Free-tier limits, and no personal credentials behind a public page |
| Eval judge | A different model family (Groq `gpt-oss-120b`), binary rubric, 3 verdicts per case, hand-scored subset | The pipeline's own model as judge | A judge from the same family shares its blind spots. Agreement and variance bound how far the score can be trusted |
| Eval cases | A written rule first, then four strata, one drawn at random; expected texts written before the first run | Hand-picked cases, expectations written after seeing output | A hand-picked set flatters what the system already does well |

## Known limitations

These are the 13 known limitations, copied verbatim from `specs/requirements.md` §10.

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
