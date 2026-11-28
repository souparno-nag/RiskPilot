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
3. Before finishing, tick the task's boxes (`[x]`) in `tasks.md` and commit.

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
