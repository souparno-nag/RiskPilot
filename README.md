# RiskPilot

A LangGraph risk-reporting pipeline: market data → deterministic risk math →
backtest → anomaly detection → an LLM investigator for escalated tickers →
commentary, review, and a deterministic guardrail → a Streamlit dashboard.

> Work in progress. See `specs/` for the requirements, design, and task list.

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then choose a provider and fill in its settings
```

The LLM provider is chosen per use in `.env` (design §12.1): `LLM_PROVIDER`
for the pipeline (`openrouter`, `groq` or `claude-cli`) and `JUDGE_PROVIDER`
+ `JUDGE_MODEL` for the eval judge. `claude-cli` runs your own `claude -p`
on your Claude subscription and is for local use only: a hosted deployment
must set `RISKPILOT_HOSTED=1` (which refuses it) and use a free OpenRouter or
Groq model.

## Tests

```bash
pytest
```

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
