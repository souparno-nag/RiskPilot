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
- Run tests with `pytest`.
