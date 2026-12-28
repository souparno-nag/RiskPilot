# RiskPilot — Implementation Tasks

**Companion docs:** `RiskPilot_Requirements.md` v2.0, `RiskPilot_Design.md` v1.0
**Last updated:** 2026-08-13

---

## How to use this file

Tasks are grouped into phases. Within a phase, tasks are ordered; across some
phases they're parallel (marked ⇄). Each task lists its **deliverable**, its
**done-when** condition, and the **doc reference** for the spec.

Rules that apply throughout:

- **Write the test in the same task as the code.** Not a later phase. The tests
  are listed inline because they're the done-condition, not a cleanup step.
- **Mock the LLM in all loop tests.** Bounds and state-merging are mechanical
  properties; testing them against a live API is slow, costs money, and fails
  for unrelated reasons.
- **Commit at every task boundary.** Each is small enough to be one commit.
- **Never `git add .`** — `.env` and `data/cache/` must stay out.

Checkbox legend: `[ ]` todo · `[~]` in progress · `[x]` done · `[-]` cut

---

# Phase 0 — Project setup

### T0.1 Repo skeleton
- [x] Create the directory tree from Design §7
- [x] `.gitignore`: `.env`, `data/cache/`, `__pycache__/`, `eval/results_*.json`, `*.jsonl`
- [x] `requirements.txt`: `pandas numpy scipy scikit-learn yfinance langgraph langchain-core streamlit pyyaml python-dotenv requests pytest pyarrow`
- [x] `.env.example` with `OPENROUTER_API_KEY=`
- [x] `README.md` stub

**Done when:** `pip install -r requirements.txt` succeeds in a clean venv and `pytest` runs (collecting zero tests).

> Note: Python is pinned to 3.12. `.python-version` (containing `3.12`) is committed; the venv is created with `python3.12 -m venv .venv` (gitignored).

### T0.2 Config files and loader
- [x] `config/portfolio.yaml` and `config/thresholds.yaml` per Design §16
- [x] `adapters/config_loader.py` with dataclass-backed typed config
- [x] **All four load-time validations** (Design §16):
  1. weights sum to 1.0 ± 0.001
  2. every portfolio ticker has a `peer_map` key (empty list valid, missing key is an error)
  3. benchmark ticker resolves
  4. benchmark is not a portfolio holding
- [x] **Tier resolution**: a peer or sector ETF that is also a holding stays portfolio-tier and is dropped from the context tier. This is not an error, and the example config relies on it (AAPL ↔ MSFT)
- [x] `test_config_validation.py` — one test per validation, each asserting a loud failure, plus `test_peer_that_is_holding_stays_portfolio_tier` asserting the example config loads cleanly

**Done when:** a deliberately broken config (weights=0.9, MSFT removed from peer_map) fails at load with a clear message.

> ⚠️ Validation 2 exists because the original config omitted MSFT from `peer_map` — `check_peer_correlation` would have silently gone unavailable with no indication why.

---

# Phase 1 — Data foundation

### T1.1 `models.py` — all dataclasses
- [x] Transcribe every dataclass from Design §8: `MarketPanel`, `AssetRisk`, `PortfolioRisk`, `RiskSnapshot`, `BacktestResult`, `AnomalyRecord`, `ToolCall`, `InvestigationResult`, `CommentaryDraft`, `ReviewVerdict`, `Claim`, `GuardrailReport`
  > Note: §8 also defines `Escalation`; it is included too.
- [x] All `frozen=True`
- [x] `MarketPanel.universe` property

**Done when:** `from riskpilot.models import *` imports cleanly; no logic yet.

### T1.2 Market data adapter — two-tier universe
- [x] `adapters/market_data.py` returning `MarketPanel`
- [x] Resolve `universe = portfolio ∪ {benchmark} ∪ sector_etfs ∪ ⋃ peer_map.values()`
- [x] Fetch **`adj_close` AND `volume`** — three tools and the iforest `volume_z` feature need volume
- [x] Fetch `lookback_days + backtest_window` trading days, so the backtest has warm-up history before the lookback window
  > Note: fetches one extra price row (755) so *returns* cover exactly 250 + 504 days. Documented in Design §10.0.
- [x] Parquet cache with `fetched_at` + `last_data_date`
- [x] **`as_of` support**: return only rows dated ≤ `as_of` (default today); every date rule measures from `as_of`, never the clock
- [x] TTL invalidation: live runs — fetch > 24h old, or last data date > 3 business days behind `as_of`; historical runs — valid if the cache covers the window ending at `as_of`
- [x] Context-ticker failures populate `unavailable` and **never raise**
- [x] Drop today's unfinished trading day until after the US close (16:00 New York), and never cache it; a live cache fetched before the latest close is refetched (added 2026-12-05, Design §10.0)
  > Tests: `test_live_run_drops_unfinished_trading_day`, `test_unfinished_day_uses_new_york_time_not_local`, `test_historical_cache_from_unfinished_day_is_not_trusted`, `test_last_complete_session`.
- [x] Tests: `test_universe_includes_context_tickers`, `test_cache_invalidates_when_stale`, `test_panel_carries_volume`, `test_missing_context_ticker_does_not_fail_run`, `test_as_of_truncates_future_rows`, `test_historical_run_not_flagged_stale`
  > Note: these cover the adapter half of each §15 assertion. The halves that need later code are left for those tasks: the router verdict in `test_historical_run_not_flagged_stale` (T3.1), the tool's error result in `test_missing_context_ticker_does_not_fail_run` (T4.1), and volume reaching `InvestigationState` in `test_panel_carries_volume` (T5.2). Tests are in `tests/test_market_data.py`, all offline with a fake downloader.

> Done-when checked 2026-11-29 against real yfinance data: the example portfolio requested exactly the 19 tickers (755 × 19 adj_close and volume, no NaNs, nothing unavailable); a second fetch was served from cache; deleting `NVDA.parquet` refetched only NVDA. A historical `as_of=2020-03-20` fetch also returned 755 rows ending on that date.

**Done when:** fetching the example portfolio pulls exactly 19 tickers (5 holdings + SPY + 3 sector ETFs + 10 peers not already held: GOOGL, ORCL, AMD, INTC, AVGO, BAC, GS, WFC, CVX, COP) and a deleted cache file triggers a refetch.

> ⚠️ An unbounded cache serves frozen prices forever — manufacturing the exact stale-data condition the router exists to detect. Get the TTL right here, not later.

### T1.3 Returns
- [x] `core/returns.py`: log returns from **adjusted close**
- [x] Computed over the **full universe** — tools need peer/benchmark series
- [x] Context tickers below `min_observations`: drop, record in `unavailable`. Portfolio tickers below it: abort the run with a clear error (never drop + renormalize)
  > Note: core can't end the run itself; it raises `InsufficientHistoryError` naming each short/missing holding, which the T3.3 node turns into an abort. Design §10.1.
- [x] Test: dividend/split date does not produce a fake return spike
  > `test_dividend_and_split_do_not_produce_return_spike` in `tests/test_returns.py`, plus supporting tests for drops, aborts, gaps, and non-positive prices.

> Done-when checked 2026-11-29 on the cached real panels (live and `as_of=2020-03-20`): returns for all 19 universe tickers, 754 observations each, nothing dropped. Real splits are clean: NVDA 10:1 on 2024-06-10 → +0.74%, AVGO 10:1 on 2024-07-15 → +0.79%.

**Done when:** returns exist for every universe ticker with sufficient history.

---

# Phase 2 — Deterministic risk core

### T2.1 Single-asset risk
- [x] `core/risk.py`: historical VaR (95/99), rolling vol (20/60d annualized), excess kurtosis
  > Note: metrics use only the last `lookback_days` rows of returns, never the 250 warm-up rows (Design §10.2, added 2026-12-05). `test_metrics_use_only_lookback_window` pins it.
- [x] `AssetRisk.change`: signed change of each metric vs `direction_lag_days` earlier (ground truth for direction claims)
- [x] **Portfolio tickers only** — context tickers are never in the snapshot
- [x] Tests: `test_var_known_series`, `test_var_sign`, `test_snapshot_change_matches_recompute`
  > In `tests/test_risk.py`, plus supporting tests for the lookback window, the lagged change window, holdings-only output, gaps, vol and kurtosis.

> Done-when checked 2026-12-05: `test_var_known_series` matches the hand-computed percentiles (0.09 / 0.098). Also run offline on the cached real live panel (755 price rows → 754 returns): each holding uses exactly 504 observations, and `var_95` equals `-np.percentile` of the last 504 returns (e.g. NVDA 0.0447, AAPL 0.0269).

**Done when:** VaR on a hand-built series equals the manually computed percentile.

### T2.2 Minimal dashboard (early feedback)
- [x] `app/dashboard.py`: sidebar + Run button + per-asset metrics table
  > Sidebar: holdings and weights, lookback, VaR confidence columns, point-in-time `as_of`, Run. Also shows data status (as_of, last data date, staleness, unavailable tickers) and turns `InsufficientHistoryError` into an on-page error.
- [x] `@st.cache_data(ttl=3600)` on the fetch **only**
- [x] Graph invocation behind the explicit Run button, never on import
  > Note: no graph until T3.3, so Run calls `fetch_panel` → `compute_returns` → `compute_asset_risks` directly and builds a §9-shaped dict; T3.3 swaps in the graph (Design §13). Tests in `tests/test_dashboard.py` (offline, Streamlit `AppTest`): `test_dashboard_does_not_run_pipeline_on_load`, `test_run_button_renders_per_asset_table`, `test_short_holding_shows_error_not_crash`.

> Done-when checked 2026-12-05 by the user: `streamlit run app/dashboard.py` showed real numbers (as_of 2026-12-05, last data 2026-12-04, lookback 700 → 951 price rows; portfolio VaR 95% 1.88% historical vs 2.09% var-cov, vol 20.13%, per-asset table and correlation). The screenshot showed an up arrow on a negative "divergence" annotation; fixed with `delta_arrow="off"` on the two annotation deltas, which `test_run_button_renders_per_asset_table` now asserts. AAPL's exactly-zero Δ VaR was checked: none of the 20 returns entering or leaving the window reach its 5% tail.

**Done when:** `streamlit run app/dashboard.py` shows real VaR/vol numbers.

> Build this now, not at the end. Everything downstream is easier to debug when you can see numbers.

### T2.3 Portfolio risk
- [x] Historical simulation portfolio VaR (**primary**): current weights applied to historical returns, then empirical percentile
  > Note: over the last `lookback_days` rows, complete-case days only (Design §10.2).
- [x] Variance-covariance VaR (**secondary comparison figure**) + `vcv_divergence`
- [x] Correlation and covariance matrices, `diversification_benefit`, `mean_pairwise_corr`
- [x] `PortfolioRisk.change` for `portfolio_var_95`, `portfolio_vol`, `diversification_benefit`, `mean_pairwise_corr`
- [x] **Do not assert** the historical `diversification_benefit > 0`. Historical VaR isn't subadditive, so it can be slightly negative on correct code; warn and display instead
  > Logs a warning (`test_negative_historical_benefit_warns_not_raises`), and the dashboard shows the figure with an on-page warning (`test_negative_diversification_benefit_is_displayed_not_raised`). The dashboard now renders the full `RiskSnapshot`: portfolio cards, per-asset table, correlation matrix.
- [x] Assert the **parametric** benefit `1.645 × (Σ wᵢσᵢ − √(wᵀΣw)) ≥ 0`, with σᵢ looked up by ticker (catches matrix misalignment; guaranteed by the triangle inequality)
  > Note: uses `|wᵢ|` (identical for long-only; still valid if a short is ever configured) and raises `PortfolioAlignmentError`, not a bare `assert` (Design §10.2).
- [x] Tests: `test_portfolio_var_diversification`, `test_portfolio_var_perfect_correlation`, `test_portfolio_var_method_consistency`, `test_vcv_diversification_nonnegative`, `test_context_ticker_excluded_from_portfolio_math`
  > In `tests/test_portfolio_risk.py`, plus supporting tests for the change recompute, the lookback window, negative benefit, gaps, weights and snapshot assembly.

> Done-when checked 2026-12-05. Normal data: var-cov/historical between 0.88 and 1.15 across 200 seeds (mean 1.01). Fat-tailed data: var-cov reads lower on crash-type (negatively skewed) data on 200/200 seeds, with a gap of at least 32% of VaR. **Caveat:** on *symmetric* fat tails (Student-t) var-cov at 95% reads *higher*, because the 5% quantile sits inside the body. Design §10.2 now says so, and `test_symmetric_fat_tails_do_not_make_vcv_read_lower_at_95` pins it. The real cached panel (to 2026-11-27) shows exactly that: historical 1.86% vs var-cov 2.15% at 95%, despite excess kurtosis of 4–15. The alignment check passed on real data, and the snapshot held only the 5 holdings.

**Done when:** on synthetic normal data the two methods nearly agree; on fat-tailed data var-cov reads lower.

---

## ⇄ T2.4 and T2.5 are independent — switch when stuck

### T2.4 Backtesting
- [x] `core/backtest.py`: **rolling out-of-sample** VaR — day `t` uses only data before `t`
- [x] Test period = the full lookback window, with estimation windows drawn from the warm-up rows (`test_backtest_test_period_spans_lookback`)
- [x] Kupiec PoF (LR_uc, df=1)
- [x] Christoffersen independence (LR_ind, df=1)
- [x] Three-state status: `calibrated` / `miscalibrated` / `inconclusive`
- [x] `low_power_warning` when `n_breaches < 25`
- [x] Edge cases: log-likelihoods via `xlogy`, no `log(0)` crash; 0 breaches → `inconclusive`, all breaches → `miscalibrated`; Christoffersen with no transitions → `independent=True` + note
- [x] Tests: `test_backtest_no_lookahead` ⭐, `test_kupiec_well_calibrated`, `test_kupiec_miscalibrated`, `test_kupiec_low_sample_inconclusive`, `test_kupiec_zero_breaches`, `test_kupiec_all_breaches_miscalibrated`, `test_christoffersen_no_transitions`, `test_christoffersen_detects_clustering` ⭐
  > In `tests/test_backtest.py`, plus supporting tests (closed-form Kupiec, transition counts, gaps, iid and regime-shift sanity, holdings only). Interface and gap rule in Design §10.3.

> Done-when checked 2026-12-05: `test_backtest_no_lookahead` passes, and it fails when the estimation window is shifted to include day `t` (checked by injecting that bug). On the real cached panel (to 2026-11-27): 504 test days per holding, 27–33 breaches vs 25.2 expected. AAPL is `miscalibrated` on clustering alone (Kupiec p=0.25, independence p=0.009); the rest are `calibrated`.

**Done when:** `test_backtest_no_lookahead` passes — altering data after index `t` leaves the VaR estimate at `t` unchanged.

> ⭐ These two are the highest-value tests in the project. Lookahead bias is the classic backtesting bug; the clustering test proves you know why one calibration test isn't enough.

### T2.5 Anomaly detection
- [x] Z-score detector on rolling vol and returns, threshold ±3, severity tiers; baseline = `zscore_window` (60) days before t, excluding t
- [x] Isolation forest on `[ret, vol_20d, vol_chg, volume_z]`, `random_state=42`
  > Note: `volume_z` uses log volume; both detectors scan the lookback window, holdings only (Design §10.4).
- [x] **Contamination sensitivity check**: run {0.01, 0.02, 0.05} on Mar-2020 and mid-2017 windows; record counts and overlap in `README.md`; pick from that evidence
  > `eval/contamination_sensitivity.py` with `fetch_panel` at `as_of` 2020-03-20 and 2017-06-30 (real data). Table and reasoning in `README.md`. Kept **C = 0.02**: 0.01 leaves the forest ~90% redundant with z-score (2–3 forest-only flags), while 0.05 adds 45–67 mostly-noise forest-only flags.
- [x] `merge_anomalies`: `agreement` field — `both` promotes severity, `iforest_only` clamps to `low`
- [x] **Preserve raw isolation scores** — the escalation path needs percentile ranking, not just the clamped severity
  > `IForestScan.scores[ticker]` holds `score_samples` for every window day (lower = more anomalous). Added to state as `iforest_scores` (Design §9) for T3.2.
- [x] Ranking: `both` → `zscore_only` → `iforest_only`, capped at `top_n_per_asset`
  > Note: `merge_anomalies` returns the full ranked list; the cap is `top_anomalies(records, top_anomalies_per_asset)` (config name), kept separate so escalation never loses a recent record to it.
- [x] Tests: `test_zscore_flags_spike`, `test_iforest_deterministic`, `test_agreement_promotes_severity`, `test_agreement_clamps_iforest_only`
  > In `tests/test_anomaly.py`, plus supporting tests (baseline excludes t, lookback-only scan, vol jump, raw scores for every day, multivariate outlier, log-volume feature, holdings only, ranking and cap).

> Done-when checked 2026-12-05: `test_iforest_deterministic` passes (identical records and raw scores on identical input), and the sensitivity table is in `README.md`. Its claims were checked against the data, including where the calm window's flags fall.

**Done when:** identical input twice produces identical flags, and the sensitivity table is written down.

> ⚠️ Keeping raw isolation scores is easy to miss and blocks T3.2's path (b). The clamped severity alone can't express "extreme tail."

---

# Phase 3 — Graph assembly

### T3.1 State and deterministic routers
- [x] `graph/state.py`: `RiskPilotState` + `InvestigationState`
- [x] `Annotated[..., operator.add]` on `anomalies`, `investigations`, `errors`, `evidence`, `called_signatures`
  > Also `hypothesis_trace` (§9.1). `tests/test_state.py` pins the exact reducer keys and runs a real parallel fan-in.
- [x] `data_quality_router` (bounded single refetch; staleness measured from `as_of` using `max_data_lag_business_days`; context tickers exempt from staleness triggers; `"abort"` if a holding is still missing after the refetch)
- [x] Test: `test_missing_portfolio_ticker_aborts_run`
  > Note from T1.3: compute "missing" with `core.returns.short_holdings(panel, min_observations)` (absent or below `min_observations`).
  > Note from T1.2: extend `test_historical_run_not_flagged_stale` to assert the router returns `"proceed"`. Use `market_data.is_stale` / `business_days_behind` so the router and the cache share one staleness rule.
  > Done: `graph/routers.py` uses `short_holdings` and `is_stale` directly, and `test_historical_run_not_flagged_stale` now asserts `"proceed"`. The abort test runs a small real LangGraph data stage (stub fetch/refetch/compute_risk, real router and `abort_run` node in `graph/nodes.py`): fetch → refetch → abort, error names XOM and its adapter reason, `compute_risk` never runs, weights unchanged. Routers take `(state, cfg)`, and T3.3 binds `cfg` with `functools.partial`. "Frozen feed" = a holding's trailing 5 prices equal. Design §11 updated for all three. Supporting tests in `tests/test_routers.py` (stale/frozen refetch once then proceed, context tickers exempt, short holding aborts with its row count).
- [x] `anomaly_method_router` — two outputs, `"zscore"` (near-normal or low sample) and `"both"` (fat tails or miscalibrated); must **not** branch on `inconclusive`
- [x] `fat_tail_kurtosis` tuned on the eval set so the router actually splits cases
  > Done 2026-12-06 with `eval/run_eval.py`'s dry run on the 18 cases: 25.0 (was 6.0). Miscalibrated backtests send 15/18 to `"both"` at any threshold. 6.0 gave 18/0; any value above 21.3 gives 15/3 (83%), under the 85% guard. Plainly: the router discriminates through miscalibration, not kurtosis, on this universe; at 25 the kurtosis condition is redundant on this set. Escalations unchanged. In-sample. Design §11.2 and §16 updated.
  > Waiting on `eval/cases.yaml` (T7.2); tune it there and report the branch split (§11.2). Early read on cached real data (2026-12-05): the max holding excess kurtosis over 504-day windows ending monthly 2016–2026 (127 overlapping windows) has a median of 10.7. On kurtosis alone, 6.0 → 75% `"both"`, 10 → 57%, 12 → 30%. Miscalibration only adds to `"both"`, so 6.0 is likely near or over the ~85% guard on a high-vol-heavy eval set.
  > T3.2 sweep (113 month-end dates, 2017-06 to 2026-10): the router chose `"both"` on 111 (98%). Kurtosis alone accounted for ~75% of windows, so most of the rest comes from `"miscalibrated"` backtests: Christoffersen flags clustering even in calm windows (4 of 5 holdings on 2017-06-30). Tuning `fat_tail_kurtosis` alone may not bring the split under 85%.
- [x] Tests: `test_router_low_sample`, `test_router_near_normal_zscore`, `test_router_miscalibrated`, `test_router_ignores_inconclusive`
  > In `tests/test_routers.py`. The low-sample cutoff is `min_observations` (250) from config rather than a literal (design §11.2).

> T3.1 done: `fat_tail_kurtosis` tuned on the eval set (25.0), see above.

### T3.2 Escalation router ⭐
- [x] Three eligibility paths (Design §11.3):
  - (a) `severity=="high"` and `agreement in ("both","zscore_only")`, observed within `recency_window_days`
  - (b) a forest-flagged day (`iforest_only` or `both`) with isolation score in the bottom 0.5 percentile, observed within `recency_window_days`
    > Changed 2026-12-06 from `iforest_only` only: a `both`/`medium` record on an extreme forest day took neither path (design §11.3). `test_escalation_iforest_extreme_both_record` covers it. The real-data path counts in the done-when note below predate this change.
  - (c) `status=="miscalibrated"` AND `n_breaches > 1.5 × expected`
- [x] Priority: corroborated anomaly → `high`; anomaly alone → `medium`; backtest alone → `low`
- [x] Cap at `max_investigations`, ties broken by severity then |score|
- [x] Ranking runs in a `select_escalations` **node** that writes `escalations` + `escalated_tickers`; the `escalation_router` edge only reads them (edges can't write state)
  > Logic is pure in `core/escalation.py`, and the node is in `graph/nodes.py`. The node merges the raw `anomalies` reducer itself (`merge_anomalies` isn't idempotent). Recency counts back over the returns index. `escalation_router` itself (the `Send` edge) is T5.2. Design §7 and §11.3 updated.
- [x] Tests: `test_escalation_iforest_extreme_path`, `test_escalation_iforest_routine_does_not`, `test_escalation_anomaly_alone_suffices`, `test_escalation_backtest_alone_suffices`, `test_escalation_priority_ordering`, `test_escalation_respects_max`, `test_escalation_ignores_old_anomalies`, `test_context_ticker_cannot_escalate`
  > In `tests/test_escalation.py`, plus `test_escalation_pvalue_alone_does_not` (§15) and supporting tests: clustering corroborates, the node merges raw records, path (a) outranks (b), (b) needs forest scores, and recency is counted in trading days.

**Done when:** running against a known-turbulent window (Mar 2020) escalates at least one ticker, and a calm window escalates none or few.

> Done-when checked 2026-12-05 with `eval/escalation_check.py` (real data via `fetch_panel`, served from cache). **2020-03-20**: 5 eligible, by path (a) 4 (NVDA, JPM, MSFT, AAPL, all `both` and corroborated → `high`), (b) 0, (c) 1 (XOM, `low`). 3 dispatched: NVDA, JPM, MSFT. **2017-06-30**: 0 eligible, 0 dispatched (no anomaly in the 5-day recency window, and no breach excess). A wider sweep over 113 month-end dates (2017-06 to 2026-10): ≥1 dispatched on 48% of dates. Path (a) fires on 24 dates, (b) on 1, (c) on 33.
> Open question for the user (design §11.3): path (b) only sees `iforest_only` records, so an extreme-forest-tail day that z-score also flags at 3 < |z| ≤ 3.5 merges as `both`/`medium` and takes neither path. This happened on 3 of the 21 extreme forest days in the sweep; 2 of those holdings had no other path. Rule left as specified.

> ⚠️ **Verify escalation actually fires before building anything downstream.** The Investigator is the centerpiece; if this gate is too tight, it never runs and the ablation measures nothing. Both prior versions of this rule were structurally near-dormant.

### T3.3 Main graph wiring
- [x] `graph/build.py`: nodes + conditional edges, no LLM stages yet
  > All deterministic nodes are in `graph/nodes.py`. `escalation_router` returns `END` until T5.2 adds the `Send` fan-out (design §12.0). New state key `merged_anomalies`, written once by the merge node, because the `anomalies` reducer can't be overwritten. `select_escalations` now reads it instead of merging the raw list (design §9, §11.3). Wiring choices are in design §4.
- [x] Runs headless end-to-end producing snapshot + backtest + anomalies + escalation list
  > `tests/test_build.py`, offline. Covers the full run with an injected NVDA crash that escalates, node order ending at `select_escalations`, missing holding → refetch → abort before `compute_risk`, stale holding → one refetch then proceed, missing context ticker doesn't stop the run, the `"both"` branch runs the forest beside z-score with a single merge, a low sample runs z-score only, and `main()` prints.
- [x] Dashboard Run invokes the graph instead of calling the stages directly (added at the user's request, 2026-12-05)
  > `build.run` with a Streamlit-cached fetch; the router's refetch bypasses that cache. Renderers are unchanged. Tests: `test_run_invokes_the_graph`, `test_missing_holding_refetches_once_bypassing_cache` in `tests/test_dashboard.py`. Design §13 updated. Confirmed 2026-12-05 by the user's `streamlit run`: the as_of 2026-12-05 run shows the same figures as the headless run (VaR 95% 1.89%, var-cov 2.16%, VaR 99% 3.47%, vol 20.83%, div. benefit 1.11%, mean corr 0.22), last data 2026-12-04, and no errors.

**Done when:** `python -m riskpilot.graph.build` prints a full deterministic result.

> Done-when checked 2026-12-05 on real data. Live (`as_of` 2026-12-05, a Saturday; data through Fri 2026-12-04, not stale): it printed the portfolio, per-asset table, 5 backtests, 159 merged anomalies (method `both`) and 0 escalations, in ~5 s. `--as-of 2020-03-20`: 3 escalations (NVDA, JPM, MSFT, all `anomaly_high`/`high`), matching the T3.2 check.

---

# Phase 4 — Tools and LLM adapter

## ⇄ T4.1, T4.2, T4.3 are independent

### T4.1 Diagnostic tools ⭐
- [x] `core/diagnostics.py` — all 8 tools per Design §12.0
- [x] Correct dependencies: `panel` for `check_volume_profile`/`decompose_drawdown`/`check_data_integrity`; `backtest` for `check_breach_clustering`; context tickers for `compare_to_benchmark`/`check_peer_correlation`
- [x] Every tool returns `ToolCall` with both `result_summary` (LLM-readable) and `result_values` (machine-checkable)
- [x] Structured errors into `result_values` — **never raise**
- [x] Empty peer list → explicit "no peer group configured"
- [x] Tests: `test_each_tool_returns_toolcall`, `test_tool_error_does_not_raise`
  > Note from T1.2: extend `test_missing_context_ticker_does_not_fail_run` so a peer missing from the panel (absent column + `panel.unavailable` entry) yields a "peer data unavailable" error result.
  > Done in T4.1: XOM with CVX/COP missing gives `peer_data_unavailable`; AAPL with GOOGL missing runs on MSFT and lists GOOGL in `peers_missing`.
  > Note: each tool's arguments are split. The LLM supplies only `ticker`/`date`/`window`; `panel`/`returns`/`backtest`/`peers`/`benchmark` are keyword-only context that `call_tool(name, args, state)` injects from state (T5.1's `tool_node` calls it). `recompute_vol` takes `date` (windows fixed at 10/20/60), `find_historical_analogs` takes `date, window` (pattern defined in design §12.0), and `check_breach_clustering` reads the new `BacktestResult.breach_dates`, using `returns` as its calendar.

**Done when:** all 8 run against a real fetched panel and return well-formed results.

> Done: the user's real-data runs of `eval/diagnostics_check.py` for 2020-03-20 and live (as_of 2026-12-05, last session 2026-12-04) each gave 40 ok, 0 error results, 0 malformed: all 8 tools on all 5 holdings, through `call_tool` with the Send-payload context.

> Build these as plain tested functions **before** the loop exists. Debugging an agent loop and an untested tool simultaneously is how you lose a weekend.

### T4.2 OpenRouter adapter
- [x] `adapters/llm.py`: POST to `/v1/chat/completions`, model from config, `temperature=0.2`, `response_format=json_object`
- [x] Exponential backoff on 429/5xx, max 3 attempts
- [x] Terminal failure → append to `errors`, return `None`. **Never let an LLM exception escape a node.**
  > Note: the adapter can't write state, so `call(..., errors=errors)` appends to the list the node passes, and the node returns `{"errors": errors}`. It never raises (tested with transport exceptions and garbage responses).
- [x] Per-stage latency and token logging from day one
  > Note: `CallRecord` per call goes to the `riskpilot.llm` logger, `client.records` and `eval/llm_calls.jsonl` (via `from_config`); `usage_by_stage` sums per stage. No prompts or keys are logged.

> All tests use a fake transport (`tests/test_llm.py`, 27 tests, with a guard that fails any real HTTP request).
> Done: the user's first real call (`eval/llm_smoke.py`, model `nvidia/nemotron-3-ultra-550b-a55b:free` from `OPENROUTER_MODEL` in `.env`) succeeded on 1 attempt: JSON mode returned the requested object, parsed cleanly, 37 prompt / 98 completion tokens, 6.3 s.

### T4.3 Guardrail checks 1–3
- [x] `core/guardrail.py`: numeric verification with **hybrid tolerance** `max(0.01 × truth, 0.0005)`
- [x] Counts (`n_breaches`, `n_observations`) verified exactly, not ignored; window lengths ignored only in window phrasing ("20-day")
- [x] Attribution check — value must match that asset and metric
- [x] Direction check against the sign of the snapshot's `change` entry for that asset and metric
- [x] Tests: `test_guardrail_catches_fabrication`, `test_guardrail_catches_fabricated_breach_count`, `test_guardrail_tolerates_rounding`, `test_guardrail_tolerance_small_magnitude`, `test_guardrail_catches_misattribution`, `test_guardrail_catches_reversed_direction`

**Done when:** all five pass against hand-written fake commentary strings. **No LLM needed for this task.**

> Done: all six named tests pass (23 in `tests/test_guardrail.py`). Entry point is `verify_commentary(sections, snapshot, backtest, anomalies, rel_tol=cfg guardrail_rel_tol)`. The reading rules the spec left open (how a number gets its metric and asset, label/date/duration ignores, inherited metrics, plain "VaR" at a 99% label) are in design §10.5 "Reading rules for checks 1–3". Checks 4–5 (T6.2) add to the same report; their counts are 0 for now.

> ⚠️ Hybrid tolerance, not purely relative. A 1% relative band on VaR ≈ 0.02 is ±0.0002 — it rejects every correctly-rounded figure.

### T4.4 LLM provider per use (added 2026-12-06)
- [x] Provider chosen per use from `.env`: `LLM_PROVIDER` for the pipeline (`openrouter` default, `groq`, `claude-cli`), `JUDGE_PROVIDER` + `JUDGE_MODEL` for the T7.2 judge
- [x] Groq: OpenAI-compatible chat completions with the same body, retries and logging as OpenRouter
- [x] `claude-cli`: `claude -p --output-format json` with every tool off, run from a fresh empty temp directory, on the subscription login (API-key variables stripped from its environment)
- [x] Hosted rule: `RISKPILOT_HOSTED=1` refuses `claude-cli`; the hosted demo never uses the Claude login
- [x] Tests with the subprocess and HTTP faked
  > `tests/test_llm_providers.py` (40 tests) with a fake `run` and `post`. The `no_network` guard in `tests/test_llm.py` now also fails any real subprocess and clears every adapter variable from the environment. Checked by breaking the temp dir, the `ANTHROPIC_*` stripping and `--tools ""` in turn: each fails its test. 413 pass.
- [x] Requirements, design, `CLAUDE.md` and `.env.example` updated
  > Requirements: new §6.1 (providers per use, the hosted rule), §1, §4.7, §4.8, §4.11, §6, limitation 11 reworded and new limitation 13 (so T8.1 now says 13). Design: §12.1 rewritten, plus §2, §7, §14.2, §16, §17. Also README setup and the `llm.model` comment. `requirements.txt` needs nothing new: the CLI path uses `subprocess` and `tempfile`.
- [x] One real `claude-cli` smoke call (user)

> Done: the user's smoke call (2026-12-06, `eval/llm_smoke.py --provider claude-cli`, no `CLAUDE_CLI_MODEL`, so the CLI default) succeeded on 1 attempt in 2.7 s. The CLI reported `claude-opus-5-5`, and the reply was exactly the requested object and parsed cleanly. 643 prompt / 20 completion tokens. The same prompt was 37 prompt tokens on OpenRouter, so the CLI adds roughly 600 tokens of its own context per call. Token counts on `claude-cli` include that overhead. All flags were accepted, `--safe-mode` included.
> For T7.2: with `CLAUDE_CLI_MODEL` blank, the model is whatever the CLI defaults to, which can change. Setting it pins the model the eval reports.
> Two more smoke calls by the user (2026-12-06):
>   - **Judge on Groq:** `eval/llm_smoke.py --role judge` with `JUDGE_PROVIDER=groq`, `JUDGE_MODEL=openai/gpt-oss-120b` (the user's chosen judge). It succeeded on 1 attempt in 0.88 s and the reply parsed cleanly: 116 prompt / 207 completion tokens. The reply itself is about 20 tokens, so roughly 190 are reasoning tokens. Those count toward Groq's free tokens-per-minute limit (reportedly ~8K; not confirmed from an official source). T7.2 has to size judge prompts with that in mind.
>   - **Pinned Claude model:** `eval/llm_smoke.py --provider claude-cli --model claude-opus-5-5` succeeded on 1 attempt in 2.4 s. The CLI reported `claude-opus-5-5`, the model asked for: 644 prompt / 20 completion tokens.

**Done when:** the user's smoke call on `claude-cli` returns a parsed JSON object.

---

# Phase 5 — The Investigator ⭐

### T5.1 Subgraph skeleton with mocked LLM
- [x] `graph/subgraph.py`: `investigator_node`, `tool_node`, `conclude_node`
- [x] Declare `pending_tool` / `pending_args` in `InvestigationState`
- [x] `hypothesis_trace` appended each LLM turn; `changed_hypothesis` assigned retroactively at conclusion (`None` for a result the LLM never saw), not in `tool_node`
- [x] `add_edge("tools", "investigator")` — **the cycle**
- [x] `called_signatures` no-repeat guard (2× identical → refusal note, tool not re-executed)
- [x] Iteration cap → `terminated_by="iteration_cap"`, a **normal outcome, not an error**
- [x] Tests with scripted mock LLM: `test_investigator_respects_iteration_cap` ⭐, `test_investigator_no_repeat_calls`, `test_investigator_terminates_on_conclude`, `test_evidence_chain_ordering`, `test_changed_hypothesis_labels`

**Done when:** an always-call-tool mock terminates cleanly at 6 iterations. **No real API calls in these tests.**

> Done: `test_investigator_respects_iteration_cap` runs an always-call-tool mock: 6 LLM calls, 6 tool runs, `terminated_by="iteration_cap"`, no error. 17 tests in `tests/test_investigator.py`, all with a scripted fake LLM and the real tools on synthetic data. `tool_node` goes through `diagnostics.call_tool`, so an unknown tool or bad args is an error `ToolCall` in the evidence and the loop goes on (§17). `conclude_node` builds the result on every path (concluded, cap, error). The LLM failing, or replying with something unusable, ends with `terminated_by="error"`. New `InvestigationState` keys: `reasoning`, `model`, `error`. Design §9.1 and §12.0 updated to match.
> The prompt is a minimal inline template (`render_prompt`) for now. The `prompts/investigator.txt` file, the 60 s timeout and the log are T5.3. The checkpointer and `recursion_limit` at invoke time are for T5.2's `investigate` wrapper (`build_investigator(cfg, llm)`).

### T5.2 Send fan-out
- [x] `escalation_router` returns `[Send("investigate", {...}) for t in escalated]`
- [x] Payload includes `ticker`, `trigger`, `priority`, `snapshot`, `returns`, **`panel`**, **`backtest`**, **`peers`**, **`benchmark`**
- [x] `investigate` is a **wrapper node** that invokes the subgraph and returns only `{"investigations": [result]}`. Adding the compiled subgraph directly writes `snapshot`/`returns`/`panel`/`backtest` back from every branch, which raises `InvalidUpdateError` with ≥2 parallel branches
- [x] Results merge into `state["investigations"]` via reducer
  > Note from T1.2: extend `test_panel_carries_volume` to assert `panel.volume` reaches the `Send` payload.
- [x] Tests: `test_send_fanout_count`, `test_investigations_reducer_merges`, `test_parallel_investigations_no_update_conflict`, `test_escalated_tickers_populated`, `test_all_tools_runnable_from_send_payload` ⭐

**Done when:** `test_all_tools_runnable_from_send_payload` passes — every tool executes against the exact dict the router dispatches.

> Done: `test_all_tools_runnable_from_send_payload` passes. All 8 tools run with no error against each `Send.arg` that `escalation_router` returns, on a 3-escalation run. 10 tests in `tests/test_fanout.py` (fake prices and a scripted fake LLM), plus `test_panel_carries_volume` extended to the `Send` payload. `test_parallel_investigations_no_update_conflict` also shows that adding the compiled subgraph directly raises `InvalidUpdateError`. The wrapper turns a branch that raises into a `terminated_by="error"` result for that ticker only (§17). `build_graph(cfg, fetch=, llm=None)`: with no `llm` the run ends after `select_escalations` as before, so the dashboard and headless run make no paid calls until T5.3. With no writer yet, `investigate` and the no-escalation branch both go to END. Design §4, §12.0 and §17 updated.

> ⭐ This test asserts the contract between dispatch and tools. An earlier draft left three tools unreachable because the payload omitted `panel`, and two more with nothing to compare against. It catches that whole class before any of it costs you debugging time.

### T5.3 Real LLM + prompt
- [x] `prompts/investigator.txt` per Design §12.0
- [x] **`inconclusive` explicitly stated as a correct answer** — without this the model always manufactures a confident hypothesis to fill the schema
- [x] 60s per-investigation timeout
- [x] `eval/investigator_log.jsonl` instrumentation **from the first run**
- [x] Manual smoke test on Mar 2020 (expect `market_wide`) and a single-stock gap (expect `idiosyncratic`)
  > Expectations partly met: NVDA 2020 `market_wide` ✓; JPM 2020 `regime_change` ✗ (see run 3); NVDA 2018-11-16 held `idiosyncratic` every turn but timed out at 150 s, so it never concluded (under the timeout rule it now records `idiosyncratic`/medium).

**Done when:** two escalated tickers in one run produce visibly different evidence chains. That divergence is the proof the loop does real work.

> Built: `riskpilot/prompts/investigator.txt` (design §12.0 text, plus an as_of/benchmark/peers context block and the argument conventions), loaded by `render_prompt`. Timeout: `deadline` in state, plus the wrapper stops waiting at it, with evidence kept (`terminated_by="error"`). Log: `adapters/investigation_log.py`, written by the `investigate` wrapper on every path. 12 new tests, all with a fake LLM. Smoke script: `eval/investigator_smoke.py` (dry run by default, `--live` calls the model). Design §9.1, §12.0 and §17 updated.
> Smoke dates, checked by dry run: 2020-03-20 with `--max-investigations 2` dispatches NVDA and JPM (≤ 12 calls). 2018-11-16 dispatches only NVDA (≤ 6 calls): the day after its Nov 15, 2018 earnings, −20.8% log return (z −5.97), SPY +0.3%, peers AMD/INTC/AVGO −0.6% on average, volume 3.2× its 20-day average.
> Run 1 (user, 2026-12-05, `nvidia/nemotron-3-ultra-550b-a55b:free`, 2020-03-20, NVDA + JPM): both hit the 60 s timeout (`terminated_by="error"`, so `inconclusive`). The wrapper stopped waiting with a call in flight. 7 calls completed, 8–25 s each (mean ≈ 13 s), so 60 s fits only about 4 calls on this model. All tool args were valid. Working hypotheses went `market_wide` → `regime_change` for both, after the peer correlation and the clustered backtest. Tool sequences: NVDA benchmark → peers → vol; JPM the same plus `check_breach_clustering`. They differ only because JPM fit one more call before the timeout, so this does not convincingly meet the Done-when.
> Run 2 (user, 2026-12-05, same model, 2018-11-16, NVDA, one-off `--timeout 150`): timed out again. 5 calls took 12–35 s each (mean ≈ 21 s), and a 6th was still in flight after more than 43 s. The working hypothesis was `idiosyncratic` on every turn (low, then medium), which is the expected answer, but the timeout records it as `inconclusive`. Chain: benchmark → peers → vol → volume → drawdown. In all three investigations so far, the first three calls were the same (benchmark → peers → vol). Choices diverge from call 4: JPM 2020 (clustered breaches) → `check_breach_clustering`; NVDA 2018 (independent breaches) → volume, then drawdown.
> Decided (user): keep `timeout_seconds` 60 and the free model. A timeout now keeps the latest working hypothesis and confidence, as the cap does (`timed_out` in `InvestigationState`; still `terminated_by="error"`). A failed call or an unusable reply stays `inconclusive`. Design §9.1, §12.0 and §17 updated. Under this rule, run 2 would have recorded `idiosyncratic` (medium), and run 1 `regime_change` (medium) for both tickers.
> Run 3 (user, 2026-12-05, same model, 2020-03-20, NVDA + JPM, one-off `--timeout 300`; config stays 60 s): both concluded, with no timeout. NVDA `market_wide` (high), 4 calls, 98 s. JPM `regime_change` (high), 5 calls, 184 s. 11 calls at about 26 s each.
>   NVDA: benchmark → peers(window 20) → vol → `check_breach_clustering`.
>   JPM: benchmark → peers(window 60) → vol → `check_volume_profile` → `find_historical_analogs`.
>   **Done-when met:** the two tickers' chains differ in the peer window and from call 4 on, and they reach different conclusions. Caveat: the model opens every investigation the same way (benchmark → peers → vol).
> Findings for later tasks:
>   (1) JPM moved `market_wide` → `regime_change` after reading `check_volume_profile`, whose summary rounds a ratio of 1.4992 to "1.50" next to "NOT volume-confirmed". The flag is correct, but the text reads as a contradiction. The summary format is T4.1's: not fixed here, raised with the user.
>   (2) Both reasonings name COVID-19, which no tool returned: outside knowledge. The commentary guardrail (T6.2 check 4) has to catch it if the writer repeats it.
>   (3) In March 2020 the line between `market_wide` and `regime_change` is blurred: the T7.2 eval measures it.
>   (4) On this free model a 60 s timeout ends most investigations early. The user chose to keep 60 s and the model. The user runs them: `.venv/bin/python eval/investigator_smoke.py --as-of 2020-03-20 --max-investigations 2 --live`, then `... --as-of 2018-11-16 --live`.

> ⚠️ Turn logging on now. Every investigator metric in the eval is reconstructed from this file; retrofitting means re-running everything.

---

# Phase 6 — Commentary, review, correction

### T6.1 Commentary Writer
- [x] `agents/commentary.py` — JSON in, JSON out
- [x] Prompt: only numbers from DATA; no advice; 2–4 sentences per asset
- [x] **Causal language discipline**: EXPLANATORY phrasing only for investigated tickers; RELATIONAL elsewhere
- [x] Escalated tickers must state the hypothesis and cite the evidence chain
  > Required by the prompt. `unstated_hypotheses` rejects a section that doesn't state its finding (one retry), and guardrail check 4 enforces the citation. Seen on the real model in live run 1: NVDA and JPM state their hypotheses and quote tool figures, and check 4 verifies both.

> Built: `agents/commentary.py` + `prompts/commentary.txt`; `write_commentary` node runs once after all investigations (or straight after `select_escalations`). The writer gets each investigation's hypothesis, confidence, terminated_by and evidence chain (args + result values); never `reasoning` or `result_summary`. 14 tests in `tests/test_commentary.py` + 1 in `tests/test_fanout.py`, all with a fake LLM. Design §4, §12.0, §12.2 and §15 updated.
> Smoke script: `eval/commentary_smoke.py --as-of DATE` (dry run by default; `--live` = 1 writer call, 2 if retried). It reuses the latest logged investigation per escalated ticker from `eval/investigator_log.jsonl`, so no investigator calls, and runs the guardrail on the draft. Dry run on 2020-03-20: escalated NVDA, JPM, MSFT. NVDA (`market_wide`) and JPM (`regime_change`) come from the run-3 log, and MSFT has no logged investigation, so it is escalated only. The prompt is 18,066 characters, with no reasoning and no outside-event words in DATA. JPM's volume ratio reaches the writer as 1.499, not the summary's "1.50" (T5.3 finding (1)).
> Live run 1 (user, 2026-12-06, `nvidia/nemotron-3-ultra-550b-a55b:free`, 2020-03-20, NVDA + JPM investigations reused from the T5.3 run-3 log): one call, no retry, 102 s, 5,978 prompt / 8,015 completion tokens. The draft follows the rules:
>   - causal language only for NVDA ("market-wide driver") and JPM ("regime change"), each citing its tool figures;
>   - relational or plain description elsewhere, including MSFT (escalated, not investigated);
>   - no outside events, no COVID, no advice.
>
> The guardrail first failed it on 5 of 109 claims. Four were guardrail misreadings: a bare "at 99%" label; "VaR 95%" word order; "0.7772 (AAPL-MSFT)" attributed to XOM; and "10 breaches in the last 20 days" (NVDA's `breaches_last_20d`) matched only against `n_breaches`. One was a figure missing from DATA: "the expected 5% level". All five are fixed: four in the guardrail, plus `expected_breach_rate` added to the backtest data and to the writer's DATA. Design §10.5 and §12.2 are updated, and 4 regression tests use the draft's sentences. Re-checked offline, with no new call, the same draft passes: 107/107 claims verified.
> Findings for later tasks:
>   (1) The draft is a figure dump: almost every DATA field is quoted, in long sentences, with little interpretation. Within the rules, but a quality issue for the reviewer (T6.3) and the judge (T7.2).
>   (2) 102 s for one writer call on the free model. The §17.1 budget (180 s whole run) cannot hold investigations plus writer plus reviewer on this model.
>   (3) The model echoed "rose +0.85%" and "fell -0.37%" (signed changes after a direction word). The guardrail accepts these, but they read oddly. A prompt tweak can wait for the reviewer.

**Done:** every box is ticked, and the writer's first real draft passes the guardrail once the guardrail's misreadings are fixed. T6.1 has no separate Done-when line.

**Follow-up (2026-12-06): tighten the writer (finding (1)).**
- [x] Prompt asks for interpretation in 2–4 sentences per section, not a walk through DATA; sentence and figure limits enforced (one retry); tests with the fake LLM
- [x] One live comparison call on `claude-cli`, 2020-03-20, against live run 1's draft (user runs it)

> Built: the "HOW TO WRITE: INTERPRET, DON'T LIST" block in `prompts/commentary.txt`; `commentary.length_problems` with `MAX_SENTENCES` = 4 and `MAX_FIGURES` = 6, counted by the guardrail's readers (`guardrail.split_sentences` / `figures`). An over-long section joins the existing one-retry path. Live run 1 already had 4 sentences everywhere, so the figure budget is what bites: its sections quote 12–23 figures. Tests: `test_interpreted_draft_passes_the_guardrail`, `test_writer_limits_section_length`, `test_figures_and_sentences_read_like_the_guardrail`, all on the fake LLM; 416 pass. `eval/commentary_smoke.py --live` now prints each section's sentences/figures/words beside the previous logged draft for the date. Design §12.2 and §15 updated.
> Live comparison (user, 2026-12-06, `claude-cli`, `claude-opus-5-5`, 2020-03-20, same logged NVDA/JPM investigations): one call, no retry, 36.5 s, 8,281 prompt / 3,979 completion tokens. Guardrail PASSED, 33/33 claims verified. Every section is within the limits: 3–4 sentences, 5–6 figures and 35–56 words, against live run 1's 4 sentences, 12–23 figures and 74–155 words. The prose interprets: "VaR has understated losses: 39 breaches against 25.2 expected", "diversification is doing little", "the breaches are not independent, so they have arrived in clusters". NVDA and JPM state their hypotheses and cite one or two evidence figures.
> Caveats and findings:
>   (1) Not a clean A/B: live run 1 was the free Nemotron model, so the change mixes the prompt and the model.
>   (2) The model copies the prompt's example sentences almost word for word: "Excess kurtosis of X means fat tails, so the parametric VaR is the less reliable estimate" appears in AAPL, MSFT and XOM.
>   (3) No section mentions an anomaly (live run 1 named, for example, MSFT's -15.95% on 2020-03-16), and MSFT's escalation isn't mentioned. These are omissions the reviewer may flag.
>   (4) The breaches-against-expected line repeats in every holding's section although the summary already says all backtests are miscalibrated.

### T6.2 Guardrail checks 4–5
- [x] Check 4 split: RELATIONAL markers → snapshot verification (Category A); EXPLANATORY markers → investigation gating (Category B)
- [x] Check 5: evidence-chain citation verification
- [x] Tests: `test_guardrail_catches_external_causal`, `test_guardrail_allows_investigated_causal`, `test_guardrail_catches_contradicting_causal`, `test_guardrail_catches_uncited_evidence`, `test_guardrail_allows_snapshot_relational`, `test_guardrail_portfolio_paragraph_can_pass` ⭐

**Done when:** a portfolio paragraph using relational language passes with **zero** investigations.

> Done: `test_guardrail_portfolio_paragraph_can_pass` passes. A four-sentence relational paragraph (in line with, as, alongside, reflecting, consistent with) passes with `investigations=[]` and with none, and every claim is verified. The same paragraph with one "driven by" fails on that sentence only. 32 tests in `tests/test_guardrail.py` (9 new), 315 in the suite. The investigation fixtures copy evidence values from the live T5.3 runs.
> Entry point: `verify_commentary(..., investigations=state["investigations"])` (a list, or a dict by ticker). New `Claim.note` says what failed, in words, for T6.4 to send back to the writer. The reading rules are in design §10.5 "Reading rules for checks 4–5"; §8 and §15 were updated too.
> Outside events (finding (2) of T5.3): a sentence naming something no data source knows fails check 4 in either category, with or without a marker: an event word (pandemic, earnings, rate cut...) or an unknown capitalized name mid-sentence (COVID-19, Fed, S&P). `test_guardrail_catches_external_causal` covers "driven by the COVID-19 crash" with a matching `market_wide` investigation and cited evidence, and the live run's reasoning copied verbatim. Both fail on COVID-19 alone. Also covered: the live runs' "7.7x its baseline", the model's own arithmetic, which is `uncited_evidence`.
> Limits, for T6.1's prompt and the T7.2 eval: explanatory sentences must name the hypothesis ("market-wide", "idiosyncratic"...) and cite an evidence figure in the same section. A benchmark or peer ticker counts as known only when a tool returned it, so naming SPY with no investigation fails. A capitalized outside name at the very start of a sentence is not caught unless it is an event word.

> ⚠️ That last test is a regression guard. The earlier rule failed every portfolio paragraph on every run with no possible path to passing — the correction loop would exhaust both retries forever.

### T6.3 Reviewer
- [x] `agents/reviewer.py` — **three** verdicts: disagree / commit / **affirm**
- [x] Prompt states plainly that affirm is correct for a good draft
- [x] Validation: disagree needs non-empty `revised_sections` keyed by `portfolio_summary` or a drafted ticker, commit needs `added_observation`; retry once, then `affirm` + `inconclusive`
- [x] Final text = draft with revised sections swapped in (or observation appended); the guardrail checks this final text, not the draft
- [x] `eval/reviewer_log.jsonl` from the first run
- [x] Planted-error harness: inject known errors, measure catch rate
  > Harness built: `eval/planted_errors.py` (10 error kinds + clean controls), 5 offline tests in `tests/test_planted_errors.py`. The catch rate needs the live run.

> Built: `agents/reviewer.py` + `prompts/reviewer.txt`; nodes `review_commentary` and `guardrail_check` (the guardrail on the final text; T6.4 adds the retry edge); state key `final_commentary`; `adapters/review_log.py` → `eval/reviewer_log.jsonl`, with the guardrail on both the draft and the final text. 20 tests in `tests/test_reviewer.py` + 2 in `tests/test_fanout.py`, all with a fake LLM; 360 pass. Design §4, §9, §12.3 and §15 updated.
> Dry run, 2020-03-20, base = live writer draft 1 (passes the guardrail). All 10 kinds plant, spread over the 5 holdings: AAPL 1, MSFT 2, XOM 2, JPM 3, NVDA 2. The guardrail flags the 8 visible kinds and misses `wrong_status` and `omitted_finding`, as designed.
> Live run 1 (user, 2026-12-06, `nvidia/nemotron-3-ultra-550b-a55b:free`, run `6678ca9c`): partial. The first 5 cases were reviewed, and all 5 were caught and fixed: fabricated VaR, fabricated breach count, misattributed VaR, reversed direction, outside cause (the Fed). Each was a `disagree` revising exactly the planted section, the planted text was gone from the revision, and the revised text passes the guardrail, so the reviewer added no new error.
>   The other 7 calls failed: HTTP 429, OpenRouter's free-model daily limit ("free-models-per-day"). The 7 cases are uninvestigated_causal, contradicted_hypothesis, uncited_evidence, wrong_status, omitted_finding and both controls. So nothing is known yet about the two guardrail-invisible kinds or the false-alarm rate.
>   The harness printed "catch rate 5/10" because it scored the unreviewed cases as misses (and the unreviewed controls as clean). That was a harness bug, now fixed. Unreviewed cases are left out of every rate and listed apart, and the run stops at the first failed call and prints a resume command, instead of spending 3 attempts per remaining case. With that rule this run reads 5/5 caught and fixed, guardrail-invisible 0/0, false alarms 0/0. Tested in `test_summary_leaves_failed_calls_out` and `test_resume_command`.
> Live run 2 (user, 2026-12-06, same model, run `e106413b`): the remaining 7 cases, no failed call, 7 calls at about 73 s each. uninvestigated_causal, contradicted_hypothesis, uncited_evidence and wrong_status each got a `disagree` and were fixed, with every revision passing the guardrail. omitted_finding got a `commit` whose observation restores JPM's regime-change finding with its evidence, so it is caught but not counted fixed: the rule, set before the run, is that an omitted material risk calls for `disagree`. Both controls got `affirm`.
>
> **Result, both runs (10 kinds, 1 plant each, base = live writer draft 1, 2020-03-20):**
>
> | | Caught | Fixed |
> |---|---|---|
> | All kinds | **10/10** | **9/10** |
> | Guardrail-visible | 8/8 | 8/8 |
> | Guardrail-invisible (wrong status, deleted finding) | 2/2 | 1/2 |
>
> False alarms on clean drafts: **0/2**. No revision or observation introduced a guardrail failure.
> Caveats for the T7.2 report:
>   (1) n is small: one plant per kind, one base draft, one date, two controls, so the false-alarm rate is barely measured.
>   (2) Each plant is a single blatant change in a long figure-dump draft; subtler errors (a wrong figure inside a long sentence of correct ones) were not tested.
>   (3) The reviewer and the writer are the same model.
>   (4) ~73–100 s per reviewer call on the free model, and the free daily request limit stopped run 1 after 5 calls.

**Done:** every box ticked. The reviewer caught 10/10 planted errors, including both kinds the guardrail can't see, and raised no false alarm on 2 clean drafts. T6.3 has no separate Done-when line.

### T6.4 Self-correction cycle
- [x] Guardrail failure → back to writer with the specific failed claims
- [x] Max 2 retries, then render flagged
- [x] Test: `test_self_correction_max_retries`

> Done: `test_self_correction_max_retries` passes. On the full graph (fake prices, a scripted writer and reviewer, and a fake guardrail that always fails), the run makes exactly 3 writer and 3 reviewer calls (1 + 2 retries), then ends with `correction_attempts == 2`, the guardrail failed and the final text present, shown as "FAILED, rendered flagged, after 2 correction(s)". Retries 1 and 2 carry "CORRECTION 1 of 2" / "2 of 2" and the failed claim. Breaking the router (one round too many, or never retrying) fails 6–7 of the 11 tests in `tests/test_correction.py`. 371 tests pass.
> Built: `correction_router` (deterministic) after `guardrail_check`; the writer node's correction mode (`commentary.correction_from` / `describe_failure` / `Correction`); `after_writer` ends the run when a correction's writer call fails, keeping the last checked text flagged (`correction_failed`). `max_corrections: 2` is in config/thresholds.yaml. The review log gets one line per round (`correction_attempt`). Design §4, §9, §10.5, §15 and §16 updated. No real calls: the cycle hasn't run on the live model yet.

### T6.5 Guardrail check 1: no false accepts from bare numbers (added 2026-12-25)
- [x] A bare number (no % sign) is tried as a percentage only where the metric it is matched to is a fraction, never against plain-number fields (p-values, correlations, ratios, scores)
- [x] A metric inherited from an earlier clause doesn't widen the match to any small value for that ticker: the figure must still match that metric's own value
- [x] Tests: a wrong figure that today passes (e.g. "0.92" read as 0.92% and matched to a p-value) is rejected; the guardrail still passes the stored live drafts and the T6.3 planted-error base draft

> Found 2026-12-25 while fixing the T7.1 findings (a18cc27): check 1 can accept a wrong figure. A bare "0.92" is also tried as 0.92%, and when its metric comes from an earlier clause it can match any small value for that ticker, such as a p-value. A false accept is worse than a false reject: it lets an unverified number reach the reader. Do this before the v2 eval run.
>
> **Built 2026-12-26** (design §10.5). 499 tests pass, no real calls. The new wrong-figure tests were also run against the old guardrail, where those figures passed.
> - Replayed offline, 68 stored live texts (`runs/`, the smoke log, the v1 eval's drafts): 64 pass before and after, none changed verdict. Five claims now match a different, correct field.
> - Removing the widening had hidden gaps behind it, so these readings were added: "score" as the anomaly score, "p 0.02" as a p-value, a bare "at 99%" label, the window a clause names for a borrowed volatility, and figures listed against holdings.
> - Beyond the task's wording: a bare number with no metric named is now read only as written.
> - Still open: an explicit `%` figure can match a plain field within `abs_floor`.
> - Found, not fixed: `eval/planted_errors.py --as-of 2020-03-20` takes the newest logged investigations, not the ones the base draft was written from, so the base now fails its own check (JPM's hypothesis changed) and the harness would stop (seen in an offline replay; it did so before this task too).

---

# Phase 7 — Dashboard and evaluation

## ⇄ T7.1 and T7.2 are independent

### T7.1 Dashboard build-out
- [x] Metric cards, per-asset table, correlation heatmap
- [x] Backtest panel: breach count vs expected **first**, p-value with low-power caveat second, three-state badge
  > The breach chart marks breach days on the daily returns; the VaR line itself is not drawn (the rolling VaR series isn't in state; design §13).
- [x] **Investigation panel** — hypothesis badge, confidence, `n_iterations`, `terminated_by`, expandable ordered evidence chain
- [x] Commentary with guardrail + reviewer badges, retry count
- [x] **Streaming**: render metrics (~2s) and backtest (~3s) before LLM stages finish
- [x] Per-stage progress, not one opaque spinner
- [x] 180s whole-run budget → metrics-only fallback
- [x] Local Run on the configured provider; hosted mode (`RISKPILOT_HOSTED=1`) computes metrics live and shows the latest stored run's commentary and investigations, with no LLM call (added 2026-12-06 by the user)
- [x] Live timing: how long a typical March 2020 run takes on `claude-cli`, against the 180 s budget (user runs it)
  > User, 2026-12-06, `eval/timed_run.py --live --no-budget`, `claude-opus-5-5`, warm cache, 3 escalations each. Totals: 2020-03-09 89.8 s (0 corrections, passed), 2020-03-16 124.7 s (2 corrections, still FAILED, rendered flagged), 2020-03-20 98.5 s (1 correction, passed). All fit 180 s. The two runs with correction rounds are over the §17.1 targets: P50 60 s for "3 escalations + 1 correction" (measured 98.5 s) and P99 120 s (the 2-correction run took 124.7 s). Stage times are in design §17.1.

> Fixes 2026-12-06 from the user's first browser run (2020-03-20, `claude-cli` Sonnet, 76 s, under the 180 s budget):
> - **Writer notes:** a draft kept over the writer's length limits ("kept a draft with problems") no longer shows as red error boxes above the page. It is a caption in Run details (`writer_notes`), since the text still passed the reviewer and the guardrail. Test: `test_writer_notes_go_to_run_details_not_red`.
> - **Per-asset table:** now full width, so its last columns aren't clipped beside the heatmap.
> - **Timing:** the stored timeline shows the deterministic stages done by 0.6 s and the first investigation at 15 s.
>
> **Done-when confirmed by the user (2026-12-06):** in the browser run, the metric cards and tables appeared while investigations were still running.

**Done when:** deterministic results appear within seconds while investigations continue in the background.

> Built: `graph/stream.py` (background run → events, per-node `timeline`), `adapters/run_store.py` (`runs/*.json`, committed for the hosted demo), `run_deadline`/`budget_exhausted` in state with checks in the writer, reviewer and `investigate` wrapper and a new `after_review` edge, `llm.is_hosted()`, the rebuilt `app/dashboard.py`, and `eval/timed_run.py` (per-stage timing, dry run by default). Tests: `tests/test_run_budget.py` (10, fake clock), `tests/test_run_store.py` (4), `tests/test_dashboard.py` (12, a fake LLM factory in every test so none reaches a provider); 436 pass. Design §7, §9, §13, §15, §17, §17.1 updated.
> Done-when, checked offline: `test_page_stops_waiting_at_the_budget` holds an investigator call open, and the stream already has the snapshot, backtest and escalations; `test_stream_view_matches_the_final_state` has `compute_risk` finishing before any investigation. Not yet seen on a live run.
> Done-when, live: in every timed run the deterministic half finished at 0.5 s while the investigations ran to 18–30 s, through the same `graph.stream` events the dashboard draws from. Not yet watched in the browser.
> Done: the user's `streamlit run app/dashboard.py` Run on 2020-03-20 showed the metrics while investigations continued (confirmed 2026-12-06), closing T7.1.
> Findings from the timed runs, for follow-up (both fixed 2026-12-25, below):
>   (1) **Guardrail misreading (check 4).** On 2020-03-16, NVDA's "the benchmark comparison putting SPY volatility at 78.30%" failed as `unsupported_causal` ("cites no figure from NVDA's evidence chain"), although 78.30% is NVDA's own `compare_to_benchmark` result. Likely cause: 78.30% is within the 1% tolerance of NVDA's snapshot `change.vol_20d` (+78.87%), so the number is matched as snapshot data, not evidence. MSFT's identical sentence passed, since MSFT's change is +76.73%. The writer can't fix this, so both correction rounds were wasted on it.
>   (2) **Correction rounds that can't help.** Also on 2020-03-16, the reviewer's added observation ("This came alongside portfolio volatility of 29.78%…") failed check 4: a sentence starting with a pronoun names no data. `correction_from` leaves the observation out (the writer can't fix the reviewer's text), so the writer is told to return its commentary unchanged, and each round costs about 25 s. A round whose only failures are in the reviewer's observation, or that repeats the last round's failures exactly, could end the run instead.
>
> **Fixed 2026-12-25** (design §10.5):
>   (1) In a sentence that speaks for an investigation, a figure that is a tool result rounded to the precision written is matched to the evidence, even when a snapshot value is within tolerance. NVDA's "0.9206" had the same fault as "78.30%": it matched the Kupiec p-value 0.0088.
>   (2) `correction_router` ends the run when no failed claim is in the writer's sections, or when those failures repeat what the last round was sent. The first case gives up the chance that a round would work the reviewer's point into a section.
> **Changed 2026-12-26** (owner): an observation-only failure now gets one round, since the writer is sent the reviewer's point; it ends if only the observation fails again. So in (2), only the repeat exit is immediate.
> Tests: those named in design §15; 471 pass on 2026-12-25. Replaying the stored 2020-03-16 text offline, NVDA's section passes and only the reviewer's "This came…" sentence still fails. No live run since.

> The investigation panel is the demo. It makes the agent's reasoning inspectable instead of asking anyone to trust a paragraph.

### T7.2 Eval harness
- [x] `eval/README.md` — case selection methodology, written **before** cases
  > Committed alone (9f89f06) before `cases.yaml` existed. After drafting, only the known-answer table grew (3 proposed); no selection rule changed.
- [x] `eval/cases.yaml` — ~18 cases: 5 high-vol, 4 calm, 4 breach-cluster, **5 random via `random.Random(42)`**
  > Breach-cluster picks from `eval/select_breach_clusters.py` (deterministic, cached prices, no LLM). 8 known-answer cases: the 5 high-vol (incl. March 2020 market-wide, NVDA 2018-11-16 idiosyncratic), plus 3 proposed while drafting and accepted by the owner (2026-12-06).
  > Hypothesis-accuracy scoring is pre-registered in `eval/README.md` "Scoring rules" (owner, 2026-12-06): only path (a)/(b) escalations are scored; path (c) and missed escalations are reported apart; each item is correct, wrong or inconclusive; the strict headline, a market-wide/idiosyncratic split, and an optional lenient count (regime_change on a market-wide day = 0.5).
- [x] Each case sets `weights` + `as_of` and passes the same load-time validation as a live config — no benchmark as a holding, every holding in `peer_map`. Test: `test_eval_cases_pass_config_validation`
- [x] Expected summaries written **before first run**
  > Drafted 2026-12-06 from public knowledge of each period, never from system output. Reviewed, trimmed to must-have points, and `breach_cluster_2026_11` written from news coverage by the assistant at the owner's request (59b6037; rules, sources and what the reviewer had already seen in `eval/README.md` "Review"), before the first run (`20261206T092808Z`). Corrected 2026-12-06: an earlier note here said the owner did this review.
- [x] `eval/run_eval.py` — judge 3× per case, binary rubric
  > Built 2026-12-06: dry run by default; `--live` (pinned claude-cli pipeline, Groq judge 3× with `riskpilot/prompts/judge.txt`), `--ablation`, `--resume`, `--report`. Each judge call ≤ 4,000 tokens (completion cap 1,200, `reasoning_effort: low`), paced under 6,000 tokens per rolling minute. 18 tests in `tests/test_run_eval.py`, every LLM faked. Protocol pre-registered in `eval/README.md` "Running the eval".
- [x] Hand-score ≥5 cases blind; report judge-human agreement
  > Sheet built: 6 cases by `random.Random(42)`, written before judging, no verdict on it.
  > Live run `20261206T092808Z` (user, 2026-12-06): pipeline `claude-cli` (`claude-sonnet-5-5`), judge Groq `openai/gpt-oss-120b`. All 18 cases plus the 11-case ablation pass, all 87 verdicts, no failed call. Judge calls were 910–1,261 tokens each, no 429.
  > **Not blind for this run:** `run_eval.py` printed every verdict to the console, so the owner saw them before hand-scoring. Fixed in the harness (the log never shows a verdict; tested). For this run, the agreement figure must say it isn't blind, unless someone who hasn't seen the log does the scoring.
  > Sheet filled 2026-12-06 **by the assistant (Claude), at the owner's request, not by a person**. So the reported "judge-human agreement" of **4/6** is really judge (Groq `gpt-oss-120b`) versus a Claude scorer, the same model family as the pipeline under test. It is a second-judge cross-check, not the human check §14.2 asks for. The scorer hadn't opened the results or `judge.jsonl`, but had seen the ~3.67/18 aggregate. Both disagreements (`random_seed42_05`, `random_seed42_02`: assistant 1, judge 0) are calm cases where the judge read old, window-level anomalies as recent (analysis below). Each sheet note carries the same label.
  > **Owner's human score (2026-12-06):** the owner scored the 6 cases and agrees with the assistant's score on all 6 (breach_cluster_2026_11 0, breach_cluster_2015_09 1, high_vol_2018_02 0, random_seed42_05 1, random_seed42_02 1, breach_cluster_2024_08 0). **Judge-human agreement: 4/6**, with the same two disagreements (calm-style cases where the judge read old anomalies as recent). Two caveats, both to be quoted with the figure:
  >   - **Not blind:** the verdicts were printed during the run. This is the fallback the protocol allowed: score anyway and say so.
  >   - **Not independent:** the owner scored after reading the assistant's scores and notes.
  >
  > A blind, independent check would need a third person who has seen neither the log nor the sheet.
- [x] Report inter-run variance
  > Mean variance of the 3 verdicts 0.037; 15/18 cases unanimous; flipped: `high_vol_2023_05_nvda_jump` (0,1,1), `calm_2023_12` (0,1,0), `breach_cluster_2015_09` (1,0,1). The rubric is stable enough to quote.
- [x] Metrics: anomaly router branch split, escalation rate by trigger path, tool-call efficiency, hypothesis distribution (incl. **inconclusive rate**), mean iterations, cap rate, hypothesis accuracy on known cases, reviewer base rates + catch rate + guardrail correlation
  > From `eval/results_20261206T092808Z.json` (`--report`, 2026-12-06; pipeline `claude-cli` `claude-sonnet-5-5`, judge Groq `openai/gpt-oss-120b`):
  > - **Headline 3.67/18 (0.20)**, majority-pass 4/18. By stratum: high_vol 1.67/5, calm 0.33/4, breach_cluster 0.67/4, random 1/5.
  > - **Escalation** 11/18 cases (≥5 ✓); tickers by path: a 19, b 1, c 1.
  > - **Investigator** (21 investigations): **known-answer accuracy 17/17 strict** (market-wide 14/14, idiosyncratic 3/3; 0 wrong, 0 inconclusive; lenient also 17/17); 1 path-(c) item unscored (NVDA 2022-09-19, inconclusive). Hypotheses: market_wide 71%, idiosyncratic 19%, inconclusive 9.5%, regime_change 0, data_artifact 0. Tool-call efficiency 0.525 (42/80). Mean iterations 3.81 (3–5); all 21 concluded, cap rate 0.
  > - **Reviewer** (39 reviews): disagree 36%, commit 64%, **affirm 0%**. φ with "guardrail failed the draft" = −0.003 (5 both, 9 reviewer only, 9 guardrail only, 16 neither): disagreements don't track guardrail failures. Commit audit 19/25 substantive (assistant-labelled, see the sheet's rule). Planted-error catch rate (T6.3, free model, not rerun): 10/10 caught, 9/10 fixed, 0/2 false alarms. A metric bug first reported 10/12 and 0/0, counting the controls as plants; fixed in 10299fd with a test.
  > - **Guardrail** failure rate 2/18 (`calm_2017_11`, `breach_cluster_2015_09`), rendered flagged.
  > - **Anomaly router** 15/18 `both` at `fat_tail_kurtosis` 25 (in-sample; at 20 it is 16/18, over the 85% guard).
- [x] **Ablation run** with the Investigator disabled
  > On the 11 escalated cases: **1/11 with the Investigator off vs 3.33/11 on**. Off, only `random_seed42_03` passes. On, the passes are the cases where the move's own ticker was investigated (`high_vol_2018_11_nvda_gap` 3/3, `random_seed42_03` 3/3, `high_vol_2023_05_nvda_jump` 2/3).

> **Why the headline is low (analysis, 2026-12-06).** From the judge's reasons and the outputs. It is mostly the writer, not the analytics:
> 1. **The writer leaves out the recent move** (about 8 cases: 2018-02, 2020-03, 2025-04, 2024-08, 2026-11, 2022-09-19, 2024-04-25, 2022-05 in part). Each section follows one template: volatility level and change, backtest count and status, then a kurtosis "parametric VaR is less reliable" sentence. It rarely states the latest return or recent anomalies unless that ticker was investigated. The reviewer sees this: most of its 19 substantive `commit` observations add exactly the omitted move. But each correction round's new draft drops it again, and the same observation recurs over three rounds in 2020-03, 2023-05, 2015-09 and 2016-12.
> 2. **Old anomalies read as recent on calm days** (calm 0.33/4, plus `random_seed42_02` and `_05`). The writer quotes each holding's "most severe anomaly" from the whole 504-day window (`top_anomalies` ranks by severity, not recency), sometimes undated: a 2012 or 2013 anomaly in a 2014 case. The judge reads it as current and fails "few or no anomalies near the end". Both judge-versus-assistant disagreements are this.
> 3. **Expected-text faults from the review.** `high_vol_2018_02` requires "portfolio VaR rises", a window-level figure the data shows falling (−0.06%). The review's own rule 2 should have made it optional. The breach-cluster cases ask for "recent breaches bunched", a 20-day statistic the writer's DATA only carries for an investigated ticker.
> 4. **Not the Investigator:** 17/17 known answers, and the ablation shows it lifts the score (1 → 3.33 of 11).
>
> Fix direction, for a later and explicitly post-hoc rerun. Run `20261206T092808Z` stays the pre-registered headline.
> - Give the writer each holding's latest return and its recent-window anomalies, separate from older dated ones.
> - Drop the boilerplate kurtosis sentence.
> - Carry an accepted reviewer observation into correction drafts.
> - Report v1 and v2 side by side.
>
> **Fix applied 2026-12-06 (v2 code; not yet re-evaluated):**
> - The writer's DATA splits anomalies at the recency cutoff into `recent_anomalies` and dated `earlier_anomalies`.
> - The prompt leads with the recent move, treats earlier anomalies as history, limits the kurtosis sentence to where it stands out, and bans DATA key names (in the reviewer prompt too).
> - A correction round now carries the reviewer's accepted `commit` observation back to the writer.
> - Design §12.2 and the correction paragraph are updated; tests: `test_writer_data_splits_recent_and_earlier_anomalies`, `test_correction_carries_the_reviewers_point`.
>
> **v2 run `20261226T205833Z` (user, 2026-12-26; post-hoc, v1 stays the headline).** Same 18 cases, pipeline `claude-cli` `claude-sonnet-5-5`, judge Groq `gpt-oss-120b`, code at `e5bf10d` (writer fix + T6.5 + the T7.1 follow-ups + one observation-only correction round). No failed call.
> - **Headline 6/18** (v1 3.67), majority-pass 6 (v1 4). Strata: high_vol 2/5, calm 0.67/4, breach_cluster 1.33/4, random 2/5. Every stratum up.
> - **Gained:** 2020-03 (0→3/3), 2014-06 (0→2/3), 2015-09 (2→3/3), 2026-11 (0→1/3), seed02 (0→1/3), seed05 (0→2/3).
> - **Lost:** 2023-05 (2→0/3). The judge read NVDA's window-level breach count as contradicting the "not a VaR breach" must-not, an expected-text ambiguity. Also 2023-12 (1→0/3), a calm case that flipped in v1 too.
> - Verdict points 11 → 18 (+10 gained, −3 lost).
> - **Ablation:** off 3.67/11 vs on 4.33/11 (v1: 1 vs 3.33). The Investigator's measured lift shrank to +0.67, because the fixed writer now describes uninvestigated moves relationally; v1's gap largely measured the writer's omissions.
> - **Investigator:** accuracy 17/17 unchanged, the same distribution (inconclusive 9.5%); 20 concluded, 1 hit the cap. Efficiency 0.49.
> - **Reviewer:** disagree 26%, commit 46%, **affirm 29%** (v1 0%); φ with guardrail failures −0.08. Variance 0.049, 14/18 unanimous.
> - **Guardrail failure 4/18, all false rejects.** Three were holding-pair names (`JPM-XOM`) read as outside names, one "a sharp rise in correlation" tied to the wrong metric. Fixed after the run in `af11fec`, with tests; replaying v2's 18 final texts offline, 4 failed → 0, and no other verdict changed.
> - **Still failing:** 2018-02 (expected-text fault); 2025-04 and seed01 ("unremarkable" for holdings that fell sharply without an anomaly, from the writer prompt, changed in `af11fec`); most calm cases.
> - Not repeated for v2: hand scoring.
>
> **v3 code (2026-12-27, at the user's request; not evaluated).** Writer DATA now carries recent context (`core/context.py`, design §12.2): volatility level against own history, a fall beyond the 99% VaR, bunched recent breaches, the market's direction; weak single-detector flags are no longer listed as recent. Ceiling on these 18 cases is **at most 17/18**: `high_vol_2018_02` requires portfolio VaR to rise, and it fell (-0.06%), so no truthful commentary passes. Expected texts and judge stay unchanged. Any v3 score is tuned on these cases; report it as such.
>
> **v3 run `20261228T025002Z` (user, 2026-12-28; post-hoc and tuned on these cases; v1 stays the headline).** Code `aee4fdf`, same models and cases, no failed call.
> - **Headline 10/18** (v1 3.67, v2 6). Strata: high_vol 2/5, calm 2.33/4, breach_cluster 1.67/4, random 4/5. Ablation off 5/11 vs on 5.67/11.
> - **Investigator accuracy 16/17** (first miss): NVDA 2018-11-16 ran to the iteration cap and answered `regime_change`, not idiosyncratic.
> - Reviewer disagree 15% / commit 27% / affirm 58%. Variance 0.025, 16/18 unanimous.
> - Guardrail failures 2/18, both explanatory sentences without a supported hypothesis (2023-05: the hypothesis not restated; 2026-11: a finding cited under `inconclusive`). Not fixed.
> - **Still 0/3:** 2018-02 (expected VaR rise did not happen); 2023-05 (breach count read as a VaR breach); 2025-04 (wants large losses on every holding); 2017-11 (wants very low portfolio volatility); 2024-08 (wants same-day losses); 2026-11 (second NVDA loss and others' falls missing); seed04 (market pullback missing). 2023-12 passed 1/3.
> - README "Post-hoc v2 and v3" reports this. Tuning stops here: further work on these cases would measure fit to them.
>
> Caveat: v2 is post-hoc on the cases its fix came from, so it flatters the change. The `af11fec` fixes are not evaluated. Re-tuning against these 18 cases would make them a training set; a further measurement needs new cases drawn by the same written rules. README "Post-hoc v2" reports all this.

**Done when:** results JSON contains every metric in Design §14.3 and ≥5 of 18 cases escalated.

> ⚠️ If escalation fires on fewer than ~5 cases, go back to T3.2 and loosen thresholds. Every investigator metric depends on it, and the ablation is measuring nothing without it.

---

# Phase 8 — Documentation

### T8.1 README
- [x] What it does, architecture diagram, setup, run instructions
- [x] **Contamination sensitivity table** from T2.5
- [x] **Eval results** with strata breakdown and judge agreement
  > Reports run `20261206T092808Z` as the results. It says plainly that the writer was changed after that run, based on its analysis, and that the changed writer has not been re-run yet (the owner's instruction, 2026-12-06). Updated since: the v2 and v3 re-runs are reported in the README beside v1 (2026-12-28).
- [x] **Known limitations** — all 13 from Requirements §10, verbatim
  > 13 since 2026-12-06: T4.4 added "the eval measures a different model from the hosted demo".
  > Copied by script, and the copy was checked for an exact match. Item 8 says the escalation-threshold tuning "is documented in the eval README", but `eval/README.md` documents only the `fat_tail_kurtosis` tuning. Left verbatim. Gap closed at the owner's request: `eval/README.md` "Escalation thresholds: how they were set" says plainly that the values were set in the design and checked (T3.2 real-data sweep; 11/18 cases escalated in the eval), never tuned by a search.
- [x] Design decisions with the rejected alternative for each

### T8.2 Interview prep notes (not committed)
Have an answer ready for each:
- Why historical simulation over variance-covariance for portfolio VaR?
- Why report Kupiec with a low-power caveat instead of pass/fail?
- What does Christoffersen catch that Kupiec can't?
- Why is routing rule-based but investigation LLM-driven?
- Why does the guardrail contain no LLM call?
- Why three reviewer verdicts instead of the paper's two?
- What did the ablation show, and what would you conclude if it showed nothing?
- Walk through one case the system got wrong.

---

## Cut order if time runs short

1. Phase 8.1 polish
2. Dashboard polish — **keep the investigation panel**
3. Variance-covariance comparison figure
4. Self-correction cycle (T6.4)
5. Reviewer (T6.3) — the Investigator is the stronger component
6. Trim the toolbox from 8 tools to 4 — the loop is the point, not breadth

**Never cut:** the Investigator loop, the guardrail, the eval harness. Those three are what make the project defensible rather than impressive-sounding.

---

## Critical path

`T0.2 → T1.1 → T1.2 → T1.3 → T2.1 → T2.4/T2.5 → T3.2 → T4.1 → T5.1 → T5.2 → T5.3 → T6.1 → T7.2`

Everything else can slip without blocking the eval result, which is the artifact worth having.
