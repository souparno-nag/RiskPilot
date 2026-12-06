# Eval: case selection methodology

Written 2026-12-06, **before** any case was chosen (tasks T7.2, design §14).
This file is the rule. `eval/cases.yaml` is what the rule produced, and
`tests/test_eval_cases.py` checks that the file still follows it.

Hand-picking every case builds a set that flatters what the system already
does well. So most of the set is chosen by a written rule, one stratum is
drawn at random, and every expected summary is written before the system
has run on that case.

## Order of work

1. This README: the strata, the rules, and what an expected summary is.
2. `eval/cases.yaml`: the cases, each with an expected summary **drafted from
   what is publicly known about that period**. Never from system output: no
   case's expected text may come from a dashboard run, a log, or a smoke
   run. The breach-cluster stratum is *selected* by a deterministic
   backtest scan (below), but its expected text is still written from the
   period, not from the scan.
3. The owner reviews every draft. Each case carries
   `expected_status: draft` until then; reviewed ones become `reviewed`.
   Done 2026-12-06 by the assistant at the owner's request: see "Review"
   below.
   **No eval run happens while any case is a draft** (`run_eval.py` will
   refuse to start).
4. First run.

## Review (2026-12-06)

At the owner's request, the assistant reviewed every draft, rewrote
`breach_cluster_2026_11` (after the drafter's training data) from public
news coverage, and set all 18 cases to `reviewed`. The `known_answer`s and
the scoring rules were the owner's decisions earlier the same day and were
not changed. No figure, case or date changed; only `expected` texts.

Rules applied to every case alike:

1. **2–4 must-have points.** The judge passes a case only if *every* point
   in `expected` is in the output, and the writer produces 2–4 sentences per
   section. A long checklist would fail correct commentary, so each case
   keeps only what a correct, concise commentary must say, plus its
   must-nots.
2. **"May" for anything the public record can't settle**: window-level
   correlation and diversification moves (two-year statistics barely move
   in a few days), calm-window backtest calibration (it depends on the
   earlier estimation windows), and whether a given day crosses a VaR or
   anomaly threshold when the move is borderline.
3. **No hypothesis label in `any_escalated` cases.** Hypothesis accuracy is
   scored separately under the rules below, and a path-(c) investigation
   may fairly answer `regime_change`; requiring "market-wide" in the judged
   text would score the same thing twice and penalize an unscored item.
4. **The three single-stock cases keep their finding** ("specific to NVDA
   / AAPL rather than shared by the market"), worded without the label, so
   the Investigator ablation has something to measure.

**What the reviewer had already seen.** The review was meant to use public
knowledge only, but the reviewing assistant had, earlier in the project,
seen system output for two of these dates: 2020-03-20 (escalations, the
NVDA and JPM investigations and a writer draft, from the T3.2, T5.3 and
T6.1 checks) and 2018-11-16 (the T5.3 smoke-test dry run: NVDA's move and
its benchmark, peer and volume figures). The edits to those two cases follow
the four rules above and add no point taken from that output, but the
reviewer was not blind to them. The dashboard run store (`runs/` at the repo
root, which holds runs on 2020-03-20) and the dry run's per-case table were
not opened during the review.

**`breach_cluster_2026_11` sources** (news coverage, figures approximate and
disagreeing between outlets): heygotrade.com NVDA news for Nov 23 and Nov 25,
2026; cnbc.com, 2026-11-16, on NVDA and its CEO's resignation; qz.com on
NVDA's November 2026 slide; chase.com's November 2026 market recap;
stl.news's weekly update ending Nov 20, 2026. Mixed market-wide and
stock-specific causes, so it is not a known answer.

## The portfolio

Every case holds the house portfolio, `config/portfolio.yaml`'s weights
(AAPL 0.25, MSFT 0.25, NVDA 0.20, JPM 0.15, XOM 0.15), with
`lookback_days: 504`. Only the date changes between cases. That keeps the
comparison clean: different results come from different markets, not from a
different book.

Each case sets `weights` and `as_of` and goes through the same load-time
validation as a live config (`config_loader.build_config`, design §16):
weights sum to 1, every holding has a `peer_map` entry, and the benchmark is
not a holding. Test: `test_eval_cases_pass_config_validation`.

## Strata (18 cases)

| Stratum | n | How chosen |
|---|---|---|
| `high_vol` | 5 | By hand: stress episodes with a publicly known cause |
| `calm` | 4 | By hand: low-volatility periods (negative cases) |
| `breach_cluster` | 4 | By rule, from a deterministic backtest scan |
| `random` | 5 | `random.Random(42).sample()` over the full history |

The report gives every score per stratum as well as overall, so a headline
carried by the hand-picked strata shows as such.

### `high_vol` (5, chosen)

Stress episodes whose cause is public, so they also serve as the
**known-answer cases** for hypothesis accuracy (below). The mix is deliberate:
three market-wide shocks and two single-stock moves, so an investigator that
always answers "market-wide" cannot score well.

| Case | as_of | Why |
|---|---|---|
| Feb 2018 volatility shock | 2018-02-08 | Broad sell-off; the S&P 500 fell about 4% on Feb 5 and again on Feb 8 |
| NVDA earnings miss | 2018-11-16 | NVDA fell about 19% the day after its Nov 15 results; a single-stock gap |
| March 2020 crash | 2020-03-20 | The COVID-19 crash, the clearest market-wide shock in the data |
| NVDA guidance jump | 2023-05-25 | NVDA rose about 24% on its May 24 guidance; a single-stock gap upward |
| April 2025 tariff shock | 2025-04-04 | Broad sell-off after the Apr 2 tariff announcement: the S&P 500 fell about 5% on Apr 3 and 6% on Apr 4 |

Design §14.1 lists Oct 2022 as an example high-vol window. It is not used:
it has no clean known answer, and the slot went to the second single-stock
case, NVDA 2023-05-25, to balance the known answers.

### `calm` (4, chosen)

Periods with low market volatility in the weeks before `as_of`. Their correct
output is boring: few or no anomalies, no escalation driven by the recent
days, no alarm. The trailing two-year window can still hold an earlier
stress episode, which can show up in the backtest. Each case's expected text
says so where it applies, from the period's history.

| Case | as_of | Trailing window holds |
|---|---|---|
| Mid-2014 low volatility | 2014-06-27 | The mid-2013 rate scare (mild) |
| Late-2017 record-low volatility | 2017-11-03 | The early-2016 sell-off, the Jun 2016 Brexit vote |
| Late-2019 rally | 2019-12-27 | The Feb 2018 shock and the Q4 2018 sell-off |
| Late-2023 rally | 2023-12-15 | The 2022 bear market |

### `breach_cluster` (4, chosen by rule)

Chosen from backtest output, as design §14.1 requires, but by a fixed rule
instead of by eye. The scan is `eval/select_breach_clusters.py`. It is
deterministic and makes no LLM call.

1. For each holding, the out-of-sample 95% historical VaR series over the
   whole cached history (`core.backtest.rolling_var`, `backtest_window` 250
   days), and its breach series (`core.backtest.breaches`). A day's VaR uses
   only the 250 days before it, so the breach series doesn't depend on any
   case's `as_of`.
2. Each business day's **score** is the most breaches any one holding had in
   the last 20 trading days up to and including that day. It is the cluster
   a run on that `as_of` would see (`check_breach_clustering`'s
   `breaches_last_20d`).
3. Candidates are trading days from the 20th day with a VaR estimate through
   2026-11-30. A candidate is **excluded** if it is within 126 business days
   (about six months) of a `high_vol` or `calm` case.
4. Pick greedily: the highest score first (ties: the earliest date), then
   the next highest that is at least 126 business days from every pick so
   far, until there are 4.

The scan reads the cached prices from 2014-05-27, where the cache started
when the cases were chosen, so the breach series starts in mid-2015.
Clusters before that can't be chosen. That is a limit of the scan, not of
the rule. The start is pinned in the script: an eval run on an older case
extends the cache backwards, and the scan must still give the same picks.
The script prints its candidates, so the choice can be rerun and checked.

### `random` (5, drawn)

The only stratum no person chose. The rule, exactly:

```python
import random
import pandas as pd

population = [d.date() for d in pd.bdate_range("2012-09-04", "2026-11-30")]
dates = random.Random(42).sample(population, 5)  # kept in draw order
```

- The start, 2012-09-04, is the first business day on which every ticker in
  the universe has `lookback_days + backtest_window + 1` (755) trading days
  of prices. AVGO, listed 2009-08-06, is the latest listing and so sets the
  start.
- The end, 2026-11-30, is the last business day of the last complete month
  before this README.
- Business days include market holidays. A drawn holiday stays as drawn: the
  run ends on the previous session, as any live run on a holiday would.
- Draws are not excluded for being near a chosen case. Overlap is part of
  being random.
- Case ids are `random_seed42_01` … `_05` in draw order.

The test recomputes the draw and checks it against `cases.yaml`.

## Known-answer cases (hypothesis accuracy)

Any case whose move has a publicly known cause gets a `known_answer`: the
tickers it applies to, the hypothesis, and the basis (the public facts). The
investigator's hypothesis can then be scored right or wrong. The five
`high_vol` cases were chosen for this. Drafting the other strata turned up
three more, added on 2026-12-06 after the cases were drawn and accepted by
the owner the same day. Only the scoring scope changed, never which cases
are in the set.

| Case | Tickers | Known hypothesis | How it got one |
|---|---|---|---|
| 2018-02-08 | any escalated holding | `market_wide` | chosen |
| 2018-11-16 | NVDA | `idiosyncratic` | chosen |
| 2020-03-20 | any escalated holding | `market_wide` | chosen |
| 2023-05-25 | NVDA | `idiosyncratic` | chosen |
| 2025-04-04 | any escalated holding | `market_wide` | chosen |
| 2015-09-01 | any escalated holding | `market_wide` | breach-cluster pick; accepted |
| 2022-09-19 | any escalated holding | `market_wide` | random draw; accepted |
| 2013-01-24 | AAPL | `idiosyncratic` | random draw; accepted |

### Scoring rules (pre-registered 2026-12-06, before any eval run)

These rules were set by the owner before the first run and do not change
after it. A rule found wanting after a run is reported as such, with the
original score kept as the headline.

**The unit** is one known-answer ticker in one case: a *known item*. For a
case with explicit tickers (NVDA, AAPL), those tickers are its items. For
an `any_escalated` case, the items are the holdings escalated in that run.

**Which items are scored.** Each known item falls into exactly one bucket,
by how the run escalated it (design §11.3):

| Bucket | Condition | Scored? |
|---|---|---|
| Scored | Escalated by path (a) `anomaly_high` or path (b) `iforest_extreme`, and investigated | yes |
| Path (c) | Escalated by path (c) `backtest_failure` | no: reported separately |
| Not escalated | A listed ticker the run didn't escalate (or an `any_escalated` case that escalated nothing) | no: reported separately as a missed escalation |

Path (c) escalates on the backtest window's failure, not on the recent move
the known answer is about. Its investigation answers a different question,
so scoring it against the move's cause would be unfair either way. Path-(c)
items are listed with their hypothesis and outcome, outside every accuracy
figure. A missed escalation is a different failure from a wrong hypothesis,
so it is counted as one, not as a wrong answer. (Confirmed by the owner.)

**Outcome of a scored item**, one of three:

- **correct**: the hypothesis equals the known one;
- **inconclusive**: the hypothesis is `inconclusive`. That includes an
  investigation that failed outright, which is recorded as `inconclusive`
  with `terminated_by: error`; `terminated_by` is reported beside each item;
- **wrong**: any other hypothesis. `regime_change` on a market-wide day is
  **wrong** in the strict count (confirmed by the owner): the shock was
  market-wide, and calling it a regime change describes how long it lasted,
  not where it came from.

**Reported figures:**

1. **Headline, strict:** `correct / scored`, with all three counts beside it,
   for example `5/8 correct · 2 wrong · 1 inconclusive`. Inconclusive is
   not correct, but it is shown apart from wrong. An agent that says "I
   don't know" is a different failure from one that confidently says the
   wrong thing.
2. **By known answer:** the same strict figure and three counts for
   market-wide items and for idiosyncratic items, separately. An agent that
   always answers market-wide would score well on the first and badly on
   the second, and only the split shows it.
3. **Lenient, optional and secondary:** as the strict count, but a
   `regime_change` on a market-wide item scores 0.5, since it is partly
   right (the move was broad; the label describes its persistence). That
   is `(correct + 0.5 × regime_change on market-wide items) / scored`. No
   other partial credit exists, and none for idiosyncratic items. It is
   reported only beside the strict figure, never as the headline.
4. **Unscored items:** every path-(c) item and every missed escalation, with
   the case, ticker, escalation path (if any), hypothesis and
   `terminated_by`.

## Running the eval (pre-registered 2026-12-06, before any run)

`eval/run_eval.py` applies these rules; `tests/test_run_eval.py` checks them
with fake LLMs.

- **No run with a draft.** `--live` refuses while any case is not
  `expected_status: reviewed`. The dry run prints only aggregates; its
  per-case table (`--show-cases`) is system output, so it stays unread until
  the review is done.
- **Pipeline:** `claude-cli` with `CLAUDE_CLI_MODEL` pinned (the run refuses
  otherwise), every case, the whole graph, no run budget (the eval scores
  the full pipeline; `--budget` applies the 180 s one). Each case's
  investigator, reviewer and LLM-call logs are kept apart under
  `eval/runs/<run_id>/logs/`, with every transcript.
- **Judge:** `JUDGE_PROVIDER`/`JUDGE_MODEL` (Groq `openai/gpt-oss-120b`), a
  different model family (the run refuses `claude-cli`). The rubric is
  `riskpilot/prompts/judge.txt`: binary, 1 only if every point of
  `expected` is in the output and nothing contradicts it. The judge sees
  `expected` and the final text as it renders (reviewer revisions and
  observation included, flagged or not), never `context`. It is sent
  `reasoning_effort: low` and `max_completion_tokens: 1200`.
- **Token limits.** Each judge call's prompt estimate plus its completion
  cap stays under 4,000 tokens, half of Groq's reported ~8,000 free tokens a
  minute (not confirmed officially). Calls are paced so the tokens used in
  any rolling minute, reasoning included, stay under 6,000, at least 3 s
  apart.
- **Case score:** the mean of 3 judge verdicts. The headline is the sum over
  cases (for example 14.3/18), with the count of cases most verdicts passed,
  and the same by stratum. A case with no checked commentary scores 0 three
  times, without a judge call. A malformed verdict is retried once; a second
  one counts as a failed call.
- **Inter-run variance:** the mean, over cases, of the variance of the 3
  verdicts, plus the share of unanimous cases and the cases that flipped.
- **Blind hand-scoring:** 6 cases, `random.Random(42).sample` of the sorted
  ids of cases with output. The sheet (`eval/runs/<run_id>/hand_scores.yaml`)
  is written before any judging and never shows a verdict; the owner fills
  it before opening the results. Agreement is the owner's score against the
  judge's majority. The same sheet labels every reviewer `commit`
  observation `substantive` or `restatement`, for the commit audit.
- **Reviewer metrics:** base rates over every logged review (each correction
  round reviews a fresh draft); the reviewer/guardrail correlation is φ
  between "disagree" and "the guardrail failed the writer's draft". The
  planted-error catch rate is T6.3's result, on its model, not rerun here.
- **Guardrail failure rate:** the share of cases with commentary whose final
  text failed the guardrail.
- **Ablation (`--ablation`):** every case the main pass escalated, rerun with
  the Investigator disabled (escalated tickers reach the writer
  uninvestigated), judged 3 times; reported as off against on over that
  same subset.
- **Failed calls:** any failed call stops the run; `--live --resume RUN_ID`
  continues it. The case in progress reruns from clean logs. A resume
  refuses if the cases file or a provider or model changed.
- **Anomaly router:** the branch split is reported over the set. Its
  `fat_tail_kurtosis` (25) was tuned on this same set (T3.1), so the split is
  in-sample.

## Escalation thresholds: how they were set (written 2026-12-06, after the first run)

Known limitation 8 (requirements §10) says the escalation thresholds are
operational parameters, not statistically derived ones, and that the
process is documented here. Put plainly: **none of these thresholds was
tuned by a search.** Each value was set in the design (§11.3, §17.1) and
then checked in the two steps below. Neither check moved a value, and the
`escalation:` block of `config/thresholds.yaml` has not changed since the
first config commit (`e3d552f`, 2026-11-28).

| Parameter | Value | Why that value |
|---|---|---|
| `recency_window_days` | 5 | Escalation asks whether something is happening *now*. Without a recency filter, every ticker is eligible on every run: a two-year window almost always has a \|z\| > 4 day, and path (b)'s own percentile always qualifies a few days. 5 trading days is one week |
| `iforest_escalation_percentile` | 0.005 (0.5%) | Kept well below `contamination` (2%), so that routine forest flags never escalate on their own. That leaves about 2–3 qualifying days per ticker in a 504-day window, and a run sees one inside the 5-day recency window only a few percent of the time |
| `breach_excess_multiple` | 1.5 | Path (c) needs a `miscalibrated` status **and** breaches above 1.5× expected (for example, 38 against 25). A Kupiec p-value alone is too noisy at n ≈ 500 to dispatch an investigation. The same multiple marks a path (a)/(b) anomaly as corroborated, which raises its priority |
| `max_investigations` | 3 | A cost and latency cap, not a statistical one. Three investigations of up to 6 iterations each, plus the writer, the reviewer and two correction rounds, come to about 24 LLM calls at worst. That keeps a run inside the design's latency targets (§17.1) |

**Check 1: real data, before the eval (T3.2, 2026-12-05,
`eval/escalation_check.py`).** The design's done-when needs a turbulent
window to escalate and a calm one not to:

- On **2020-03-20**, 5 holdings were eligible: 4 by path (a) and 1 by (c).
  The cap dispatched 3 of them.
- On **2017-06-30**, none were eligible.
- Over 113 month-end dates (2017-06 to 2026-10), at least one holding was
  dispatched on 48% of dates. Path (a) fired on 24 dates, (b) on 1 and (c)
  on 33.

**Check 2: the eval set (run `20261206T092808Z`).** The design's rule is that
the thresholds are too tight if fewer than ~5 of the 18 cases escalate,
because then the ablation measures nothing. In this run, **11 of 18 cases**
escalated:

- by ticker, path (a) 19, path (b) 1 and path (c) 1;
- 5 cases dispatched the maximum of 3 tickers.

The check passed, so no threshold was loosened or tightened.

**What changed was a rule, not a threshold.** On 2026-12-06, before the
eval run, path (b) was widened from `iforest_only` records to every
forest-flagged day (`iforest_only` or `both`). In the month-end sweep, 3 of
the 21 extreme forest days had merged as `both` at `medium` severity, which
left them on neither path; 2 of those holdings had no other path (design
§11.3). The sweep counts in check 1 predate this change and haven't been
re-run. The eval figures in check 2 come after it.

**Caveats.**

- Check 2 is in-sample: it reads the same 18 cases the eval scores. It only
  tests a floor (≥5), though; nothing was optimised on it.
- Path (b) fires rarely (1 date in 113, 1 ticker in the eval). That is
  mostly because the forest's extreme days are nearly always z-score days
  too, which go through path (a).
- Whether 0.5%, 1.5× and 5 days are the *best* values was never tested.
  They are the design's values, and they passed both checks.

## What an expected summary is

`expected` is what a correct commentary for that case contains, as the judge
reads it (binary rubric, design §14.2: 1 if the output has the expected
information and doesn't contradict it). It is written in terms of the data
the system can see:

- the direction and size of volatility and VaR moves, in words ("sharp
  rise", "low and stable"), not figures. No figure comes from a system run,
  and a precise number the system can't reproduce exactly would make the
  judge's call arbitrary;
- whether anomalies should appear, and on which holdings;
- what the VaR backtest should look like (breaches well above expected,
  clustered, or calibrated);
- for known-answer cases, the hypothesis the investigation should reach;
- what must **not** appear (alarm on a calm day, a cause for an
  uninvestigated holding).

The commentary is forbidden from naming outside events (the guardrail,
design §10.5, fails "COVID-19", "earnings", "tariffs"). So `expected` never
asks for one. The real-world cause goes in a separate `context` field, for
the owner's review and as the basis of the known answer. The judge never
sees `context`.

## Files

- `eval/README.md`: this rule.
- `eval/cases.yaml`: the 18 cases.
- `eval/select_breach_clusters.py`: the breach-cluster scan.
- `eval/escalation_check.py`: escalation on real data for any `as_of`
  (deterministic, no LLM), the threshold check above.
- `tests/test_eval_cases.py`: validation, strata counts, the random draw,
  and the draft markers.
- `eval/run_eval.py`: the harness (dry run by default); `eval/eval_metrics.py`:
  the metrics; `riskpilot/prompts/judge.txt`: the rubric.
- `tests/test_run_eval.py`: the harness with fake LLMs.
