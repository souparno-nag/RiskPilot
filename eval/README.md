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
   **No eval run happens while any case is a draft** (`run_eval.py` will
   refuse to start).
4. First run.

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

The scan reads the cached prices, which start 2014-05-27, so the breach
series starts in mid-2015. Clusters before that can't be chosen. That is a
limit of the scan, not of the rule. The script prints its candidates, so
the choice can be rerun and checked.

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
three more, added on 2026-12-06 after the cases were drawn. Only the
scoring scope changed, never which cases are in the set.

| Case | Tickers | Known hypothesis | How it got one |
|---|---|---|---|
| 2018-02-08 | any escalated holding | `market_wide` | chosen |
| 2018-11-16 | NVDA | `idiosyncratic` | chosen |
| 2020-03-20 | any escalated holding | `market_wide` | chosen |
| 2023-05-25 | NVDA | `idiosyncratic` | chosen |
| 2025-04-04 | any escalated holding | `market_wide` | chosen |
| 2015-09-01 | any escalated holding | `market_wide` | breach-cluster pick; proposed |
| 2022-09-19 | any escalated holding | `market_wide` | random draw; proposed |
| 2013-01-24 | AAPL | `idiosyncratic` | random draw; proposed |

"Proposed" known answers need the owner's confirmation, like every draft.

Scoring: every known-answer ticker that was investigated scores 1 when its
hypothesis equals the known one, else 0. `regime_change` on a market-wide
day scores 0. The shock was market-wide, and calling it a regime change
describes how long it lasted, not where it came from. T5.3 found the line
blurred in March 2020; this rule is for the owner to confirm. A known-answer
ticker that was **not escalated** is not scored for accuracy. It is reported
separately ("known case not escalated"), since a missed escalation is a
different failure from a wrong hypothesis.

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
- `tests/test_eval_cases.py`: validation, strata counts, the random draw,
  and the draft markers.
