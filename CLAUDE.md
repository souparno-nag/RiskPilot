# RiskPilot

A LangGraph risk-reporting pipeline: market data → deterministic risk math →
backtest → anomaly detection → an LLM investigator for escalated tickers →
commentary, review, and a deterministic guardrail → a Streamlit dashboard.

## Specs are the source of truth

- `specs/requirements.md`: what to build and why.
- `specs/design.md`: the contract, covering data models (§8), state (§9),
  algorithms (§10–12), the test list (§15), and config (§16).
- `specs/tasks.md`: the task list **and the progress tracker**.

Before coding, read the task in `tasks.md` and every design section it
references. If the code needs to differ from the spec, update the spec in the
same commit, or ask. Never let the two silently disagree.

## Current state

As of 2026-12-06, Phase 0 (T0.1 repo skeleton, T0.2 config loader),
Phase 1 (T1.1 `models.py`, T1.2 market data adapter, T1.3 returns), T2.1
(single-asset risk), T2.3 (portfolio risk + `RiskSnapshot`), T2.4
(backtest) and T2.5 (anomaly detection) are done, as is T2.2 (dashboard,
confirmed by the user's `streamlit run`), so Phase 2 is complete. T3.1
(state and deterministic routers) is done, `fat_tail_kurtosis` included
(tuned on the eval set to 25.0 on 2026-12-06). T3.2 (escalation) and T3.3 (main graph
wiring, dashboard Run invoking the graph) are done, so Phase 3 is complete.
Phase 4 is done: T4.1 (diagnostic tools, confirmed on real data by the
user's `eval/diagnostics_check.py` runs), T4.2 (OpenRouter adapter, mocked
HTTP, plus one real call the user ran via `eval/llm_smoke.py`) and T4.3
(guardrail checks 1–3). In Phase 5, T5.1 (investigator subgraph, mocked
LLM), T5.2 (`Send` fan-out) and T5.3 (real LLM + prompt, three live smoke
runs by the user) are done, so Phase 5 is complete. In Phase 6, T6.2 (guardrail
checks 4–5) is done; T6.1 (commentary writer, one live smoke run by the
user) is done too. T6.3 (reviewer; planted-error harness run live by the
user: 10/10 caught, 9/10 fixed, 0/2 false alarms) and T6.4 (self-correction
cycle, tested with a fake writer and guardrail) are done, so Phase 6 is
complete. T6.5 (check 1 false accepts from bare numbers) is done
(2026-12-26). T4.4 (LLM provider per use, added 2026-12-06) is done,
confirmed by the user's real `claude-cli` smoke call. In Phase 7, T7.1
(dashboard) is done (browser run confirmed by the user), so with T7.2
Phase 7 is complete. In Phase 8, T8.1 (README) is done; T8.2 is uncommitted interview notes; the post-hoc v2 eval run
(`20261226T205833Z`, 6/18) is done and reported (README, `tasks.md` T7.2). T7.2 (eval) has its README, 18 cases, validation test and
harness (`eval/run_eval.py`, dry run by default; protocol pre-registered
in `eval/README.md`). The cases were reviewed (by the assistant, at the
user's request) and the live run `20261206T092808Z` is done and reported
(headline 3.67/18; the analysis and every metric are in `tasks.md` T7.2).
The owner's hand score agrees with the assistant's on all 6 sheet cases, so
judge-human agreement is 4/6 (not blind, not independent; see T7.2). The free OpenRouter model
has a daily request limit (HTTP 429 "free-models-per-day"); plan live runs
around it, or run them on `claude-cli`. `tasks.md`
is authoritative: if this line disagrees with it, trust `tasks.md` and fix
this line.

What's in place and expected by later tasks:

- **Config:** `config/portfolio.yaml` and `config/thresholds.yaml` follow
  design §16. Load them with `riskpilot.adapters.config_loader.load_config()`,
  or with `build_config()` for raw dicts such as eval cases. Both return a
  frozen `RiskPilotConfig` with `portfolio_tickers`, `context_tickers` and
  `universe` already resolved, and raise `ConfigError` listing every problem.
- **Benchmark probe:** validation 3 calls yfinance by default. In tests,
  always pass `benchmark_probe=` a fake so nothing touches the network.
- **Market data:** `riskpilot.adapters.market_data.fetch_panel(cfg, as_of=...)`
  returns a `MarketPanel` (design §10.0). In tests, always pass
  `downloader=` a fake and `cache_dir=tmp_path` (see
  `tests/test_market_data.py`). Missing tickers are absent columns plus a
  `panel.unavailable` entry, never an exception. Use `is_stale` /
  `business_days_behind` from that module for staleness rules.
- **Returns:** `riskpilot.core.returns.compute_returns(panel, min_obs)`
  gives log returns for the full universe plus an updated panel; a short or
  missing holding raises `InsufficientHistoryError` (design §10.1).
- **Unfinished trading day:** `fetch_panel` drops rows after
  `last_complete_session(now)` (16:00 New York), so a live run before the
  close ends on the previous session while `panel.as_of` stays today.
- **Risk:** `riskpilot.core.risk.compute_snapshot(returns, weights,
  as_of=panel.as_of, lookback_days=..., direction_lag_days=...)` gives the
  full `RiskSnapshot` (holdings only, in `weights` order), computed on the
  last `lookback_days` rows. The warm-up rows are only read by the lagged
  `change` windows (design §10.2). Portfolio math uses complete-case days.
  A misaligned Σ raises `PortfolioAlignmentError`; a negative historical
  diversification benefit is only logged.
- **Backtest:** `riskpilot.core.backtest.run_backtests(returns,
  portfolio_tickers, window=backtest_window, lookback_days=...,
  confidence=0.95, kupiec_alpha=..., ...)` gives `BacktestResult`s whose
  test days are the lookback window. `rolling_var` gives the
  out-of-sample VaR series for charts.
- **Anomalies:** `riskpilot.core.anomaly.detect_zscore` and `detect_iforest`
  (which returns `IForestScan(records, scores)`), then `merge_anomalies` (full
  ranked list) and `top_anomalies` (per-asset cap). Raw forest scores go to
  state as `iforest_scores` (design §9). Lower `score_samples` means more
  anomalous, so §11.3 path (b) takes the *low* tail; note that
  `iforest_escalation_percentile` (0.005) is a fraction, while
  `np.percentile` takes 0–100. `iforest_contamination` 0.02 was chosen from
  the README sensitivity table.
- **State and routers:** `riskpilot.graph.state` has `RiskPilotState` and
  `InvestigationState` (design §9). Routers in `graph/routers.py` and nodes
  in `graph/nodes.py` take `(state, cfg)`. Bind `cfg` with
  `functools.partial` when wiring (design §11). `data_quality_router`'s
  `"abort"` goes to the `abort_run` node, which writes the error, then END.
- **Escalation:** pure logic in `riskpilot.core.escalation`; the
  `select_escalations` node reads `merged_anomalies` and writes
  `escalations` + `escalated_tickers`. The `Send`-based
  `escalation_router` is T5.2. `eval/escalation_check.py` runs the
  deterministic pipeline on real data for any `as_of`.
- **Graph:** `riskpilot.graph.build.build_graph(cfg, fetch=..., llm=None)` /
  `run(cfg, as_of=..., fetch=..., llm=None)` wire every node (design §4).
  With an `llm`, `escalation_router` sends one `Send("investigate",
  investigation_payload(...))` per escalation. `investigate` (in `nodes.py`)
  wraps the subgraph and returns only `investigations`. Both it and the
  no-escalation branch go to `write_commentary` (once per run), then
  `review_commentary` → `guardrail_check` (on the final text);
  `correction_router` sends a failed check back to the writer with the
  failed claims, at most `max_corrections` (2) times, and stops early when
  the last round's failures repeat (a failure only in the reviewer's
  observation gets one round; design §10.5), then the text renders
  flagged. Pass `review_log=ReviewLog()` in real runs. In tests, fake the
  guardrail by patching `riskpilot.core.guardrail.verify_commentary` (see
  `tests/test_correction.py`).
  With `llm=None` (the headless run, and the hosted dashboard)
  the graph ends after `select_escalations`. The merge node writes `merged_anomalies`
  (the `anomalies` reducer stays raw). Headless:
  `python -m riskpilot.graph.build [--as-of DATE]`. In tests, pass a fake
  `fetch` (see `tests/test_build.py`).
- **Dashboard (T7.1):** `app/dashboard.py` runs the graph in the background
  on Run (`graph.stream.start_run`, Streamlit-cached fetch), draws sections
  as they arrive with per-stage progress, then reruns to draw every panel
  from `st.session_state`. Local: the `.env` provider, under the whole-run
  budget (`build.budget_seconds(cfg)` → `run_deadline` in state; no LLM stage
  starts past it, `budget_exhausted` says where it ran out). A run with
  checked commentary is saved to `runs/` (`adapters.run_store`; committed,
  since the hosted deploy reads it). Hosted (`llm.is_hosted()`): no LLM
  client at all; live metrics plus the latest stored run, named with its
  provider and model. Tests use `AppTest` offline; the `offline` fixture in
  `tests/test_dashboard.py` replaces `LLMClient.from_config` in every test
  (keep it so: a real `.env` may say claude-cli). `eval/timed_run.py` times
  whole runs per stage (dry run by default; `--live`, `--no-budget`).
- **Diagnostic tools:** `riskpilot.core.diagnostics` has the eight tools
  (design §12.0). The LLM supplies only `ticker`/`date`/`window`, and
  `call_tool(name, args, state)` injects `panel`/`returns`/`backtest`/
  `peers`/`benchmark` from state. It never raises: failures are error
  `ToolCall`s. `BacktestResult.breach_dates` feeds `check_breach_clustering`.
- **Guardrail:** `riskpilot.core.guardrail.verify_commentary(sections,
  snapshot, backtest, anomalies, investigations=..., rel_tol=...)` runs
  checks 1–5 and returns a `GuardrailReport`. The reading rules are in
  design §10.5. Every check-4/5 `Claim` has a `note` saying what to fix, for
  the T6.4 retry. The writer (T6.1) must use explanatory language only for
  investigated tickers, name the hypothesis, and cite a tool figure in the
  same section. It must never name an outside event: "COVID-19" fails even
  when the investigation agrees.
- **LLM adapter:** `riskpilot.adapters.llm.LLMClient.from_config(cfg)`
  (pipeline) or `from_config(cfg, role="judge")` (T7.2 judge), then
  `client.call(prompt, stage=..., errors=errors)` returns an `LLMResponse`
  (`content`, `parsed` JSON object or `None`, `model`, tokens, latency) or
  `None` after appending to `errors`. It never raises. Providers
  (design §12.1): `openrouter`, `groq` (HTTP), `claude-cli` (`claude -p
  --output-format json`, every tool off, from a fresh empty temp dir,
  `ANTHROPIC_*` stripped from its environment). A config problem is in
  `client.problem` and fails every call before any request; scripts check it
  and print `client.describe()`. In tests, pass `post=` / `run=` fakes and
  `sleep=` a no-op (see `tests/test_llm.py`, `tests/test_llm_providers.py`);
  never real HTTP or a real subprocess.
- **Investigator subgraph:** `riskpilot.graph.subgraph.build_investigator(cfg,
  llm)` compiles the loop (design §12.0). Invoke it with a `Send`-style
  payload and `config={"recursion_limit": ...}`; the final state's `result`
  is the `InvestigationResult`. `tool_node` calls `diagnostics.call_tool`
  through the module, so tests can spy on it. Tests use a scripted fake LLM
  (`ScriptedLLM` in `tests/test_investigator.py`; the thread-safe
  `TickerLLM` in `tests/test_fanout.py` for parallel branches).
- **Investigator prompt, timeout, log:** `riskpilot/prompts/investigator.txt`
  (filled by `subgraph.render_prompt`); `investigate` sets a `deadline` and
  stops waiting at it, and a timeout keeps the working hypothesis as the cap
  does (`timeout_seconds` stays 60 on the free model, by the user's choice); pass `investigation_log=InvestigationLog()`
  (`adapters/investigation_log.py`) to `build_graph`/`run` in real runs so
  every investigation lands in `eval/investigator_log.jsonl`.
  `eval/investigator_smoke.py --as-of DATE` is a free dry run; `--live`
  calls the model.
- **Commentary Writer:** `riskpilot.agents.commentary`: `writer_data(...)`
  builds the DATA block (figures pre-formatted for quoting; investigations
  as hypothesis/confidence/terminated_by/evidence, never `reasoning`),
  `render_prompt` fills `prompts/commentary.txt`, and `write_commentary(llm,
  data, investigations=..., direction_lag_days=..., errors=...)` returns a
  `CommentaryDraft` or `None` (one retry on an unusable reply, design
  §12.2). `writer_data(..., recent_since=...)` splits anomalies into
  `recent_anomalies` and dated `earlier_anomalies` (the writer node passes the
  escalation recency cutoff); a correction round carries the reviewer's
  `commit` observation back (`correction_from(..., observation=)`).
  Sections are capped at `MAX_SENTENCES` (4) and `MAX_FIGURES` (6),
  counted by `guardrail.split_sentences`/`figures`; the prompt asks for
  interpretation, not a walk through DATA. Tests: `ScriptedLLM` in `tests/test_commentary.py`; `TickerLLM`
  answers `stage="commentary"` too. `eval/commentary_smoke.py --as-of DATE`
  is a free dry run reusing logged investigations; `--live` makes the call.
- **Reviewer:** `riskpilot.agents.reviewer.review_draft(llm, data, draft,
  errors=...)` returns a `ReviewVerdict` (affirm + inconclusive after two
  malformed replies) or `None` on a failed call; `final_sections(draft,
  review)` is the text that renders and that the guardrail checks.
  `adapters/review_log.py` writes `eval/reviewer_log.jsonl`.
  `eval/planted_errors.py --as-of DATE` is the planted-error harness (dry
  run by default; `--live` calls the reviewer once per case).
- **Provider, model and key live in `.env`** (gitignored; template in
  `.env.example`). `LLM_PROVIDER` picks the pipeline provider (default
  `openrouter`). Each provider has its own model variable (`OPENROUTER_MODEL`,
  `GROQ_MODEL`, `CLAUDE_CLI_MODEL`), which overrides `llm.model` (still
  `null` in config), and HTTP providers have their own key
  (`OPENROUTER_API_KEY`, `GROQ_API_KEY`). `JUDGE_PROVIDER` + `JUDGE_MODEL`
  set the eval judge, with no fallback to the pipeline's settings. Use
  `claude-cli` (the user's Claude subscription) for local testing and the
  eval. Use free OpenRouter/Groq for the hosted demo, and a free model as the
  judge. Never print a key. Every real call still needs the user's go-ahead,
  `claude-cli` included: it spends subscription usage.
- **The hosted demo must never use the user's Claude login.** Anything other
  people can reach runs on free OpenRouter or Groq, sets `RISKPILOT_HOSTED=1`
  (the client then refuses `claude-cli`), and has no `claude` CLI logged in.
  Never add a code path that sends other people's requests through
  `claude-cli`. Eval results describe the Claude configuration, not the
  hosted model, so reports must name the provider and model.

## Environment

- Python 3.12 (`.python-version`). The venv is `.venv`, created with
  `python3.12 -m venv .venv` and gitignored. Dependencies are in
  `requirements.txt` and already installed.
- **The user runs slow commands themselves**, such as `pip install` and long
  test or eval runs. Give them the exact command, then wait for the output.
  Quick checks are fine to run, including the fast unit test suite.

## Session workflow

Work is split into separate sessions, usually one task each.

1. Find where things stand from the `tasks.md` checkboxes and `git log`.
2. Do only the task this session was started for.
3. Keep `tasks.md` up to date as you go (rules below).

## Tracking progress in `tasks.md`

`tasks.md` is the only progress record, and the next session trusts it, so
keep it accurate. Use its legend: `[ ]` todo · `[~]` in progress ·
`[x]` done · `[-]` cut.

- **On starting a task**, mark its first checkbox `[~]` and commit.
- **As each checkbox's work lands**, mark it `[x]` in the same commit as the
  code and tests it describes. Don't save the ticking for the end.
- **Mark `[x]` only when it's actually true.** The code exists and the tests
  named on that line pass. If a test is failing or a step was skipped, leave
  it `[ ]` or `[~]` and add a short indented note saying why.
- **A task is done** only when every box is `[x]` or `[-]` and its
  **Done when:** condition has been checked, not assumed.
- **Cutting something** means marking it `[-]` with a one-line reason (for
  example, "cut: time, see cut order").
- **Stopping partway** means leaving the unfinished boxes as `[~]`/`[ ]`, adding
  a `> Next:` note under the task saying where to resume, and committing it.
- Never change a task's wording to make it look done. If the spec changed,
  update `design.md` too and say so in the commit.

Tasks marked ⇄ can run in parallel. If two run at the same time, give each
its own git worktree and branch.

## Ask before anything that needs the user

**Pause and ask, then wait for the answer.** Don't work around it, guess,
or substitute something else, when a task needs something only the user can
provide or approve:

- **Secrets and accounts:** API keys (for example `OPENROUTER_API_KEY`),
  tokens, or sign-ups. Never invent, hardcode, or commit a key. Ask the user
  to put it in `.env`, and only read it from there.
- **Data the user has to fetch:** datasets, files, or downloads that need a
  login, a licence, or a manual step.
- **Anything that costs money or calls a paid service**, such as the first
  real LLM run, or an eval run that makes many calls.
- **Choices the spec leaves open**, such as which OpenRouter model to use.

When asking, say exactly what's needed, where it goes, and why the task needs
it. Then stop and wait for the user to reply; don't keep building past that
point. Before pausing, commit finished work and leave a `> Blocked:` note
under the task in `tasks.md` saying what it's waiting on, so the next
session knows if this one ends first.

## Commits

- Commit after every meaningful change, however small.
- Commit messages (and PR titles and descriptions) must not mention Claude
  and must not carry `Co-Authored-By`, "Generated with", or any other
  attribution lines.
- Stage files by name. Never `git add .` or `git add -A`: `.env` and
  `data/cache/` must stay out.

## Architecture rules

- Layers: `app/` (renders state only) → `graph/` (LangGraph wiring) →
  `core/` (pure functions) and `adapters/` (the only code that touches
  network or disk).
- `core/` never imports from `graph/` or `adapters/`, and never does I/O.
- **No LLM ever produces a number.** The Investigator chooses which
  deterministic tools to run; every figure traces to a logged tool result.
- Routers and the guardrail are deterministic: no LLM calls.
- Thresholds and tickers live in `config/`, not in code.

## Testing

- Write each task's tests in the same task as the code. They are its
  done-condition (test names are listed in `tasks.md` and design §15).
- Mock the LLM in every agent and loop test. No real API calls in tests.
- Run tests with `.venv/bin/pytest` from the repo root. `pytest.ini` sets
  `pythonpath = .`, so tests import `riskpilot` without installing it.
