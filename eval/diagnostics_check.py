"""Diagnostic tools done-when check (Design §12.0, tasks T4.1).

Runs the deterministic graph on real data (fetch_panel through yfinance and
the parquet cache), then calls all eight tools for every holding through
`call_tool`, with the context a T5.2 `Send` payload would carry: the state's
panel, returns and backtest, the holding's peer_map entry, and the benchmark.
The date is the holding's most recent merged anomaly, or the last session.

Each result is checked for well-formedness: a `ToolCall`, a non-empty
summary, JSON-serializable `result_values` with no NaN or inf. An error
result is still well-formed, but it is listed so you can judge whether the
data justifies it.

    .venv/bin/python eval/diagnostics_check.py                 # live as_of
    .venv/bin/python eval/diagnostics_check.py 2020-03-20 ...  # any dates
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.core.diagnostics import TOOLS, call_tool  # noqa: E402
from riskpilot.graph.build import run  # noqa: E402
from riskpilot.models import ToolCall  # noqa: E402


def problems(call) -> list[str]:
    """Why ``call`` is not a well-formed `ToolCall` (empty if it is)."""
    out = []
    if not isinstance(call, ToolCall):
        return [f"returned {type(call).__name__}, not ToolCall"]
    if not call.result_summary:
        out.append("empty result_summary")
    try:
        json.dumps(call.result_values)
    except TypeError as e:
        out.append(f"result_values not JSON: {e}")
    for k, v in call.result_values.items():
        for x in v if isinstance(v, list) else [v]:
            if isinstance(x, float) and not math.isfinite(x):
                out.append(f"{k} is {x}")
    if call.error and call.result_values.get("error") != call.error:
        out.append("error code missing from result_values")
    return out


def llm_args(name: str, ticker: str, date: str) -> dict:
    choices = {"ticker": ticker, "date": date, "window": 20}
    return {a: choices[a] for a in TOOLS[name].llm_args}


def check(cfg, as_of: dt.date | None) -> tuple[int, int, int]:
    state = run(cfg, as_of=as_of)
    if state.get("snapshot") is None:
        print(f"as_of {as_of}: the graph did not compute risk: {state.get('errors')}")
        return 0, 0, 1
    inv = cfg.thresholds.investigator
    last = state["returns"].index[-1].date().isoformat()
    merged = state.get("merged_anomalies") or []
    print(f"\n=== as_of {state['panel'].as_of} (last session {last}) ===")
    if state["panel"].unavailable:
        print(f"unavailable: {state['panel'].unavailable}")

    n_ok = n_err = n_bad = 0
    for t in cfg.portfolio_tickers:
        dates = [a.observed_on for a in merged if a.ticker == t]
        date = max(dates).isoformat() if dates else last
        payload = {
            **state,
            "ticker": t,
            "peers": list(inv.peer_map.get(t, ())),
            "benchmark": inv.benchmark_ticker,
        }
        print(f"\n--- {t} (date {date}{', latest anomaly' if dates else ''}) ---")
        for name in TOOLS:
            call = call_tool(name, llm_args(name, t, date), payload)
            bad = problems(call)
            if bad:
                n_bad += 1
                print(f"  MALFORMED {name}: {'; '.join(bad)}")
            elif call.error:
                n_err += 1
                print(f"  ERROR     {name} [{call.error}]: {call.result_values['message']}")
            else:
                n_ok += 1
                print(f"  ok        {call.result_summary}")
    return n_ok, n_err, n_bad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dates", nargs="*", type=dt.date.fromisoformat)
    args = parser.parse_args(argv)
    cfg = load_config()
    totals = [0, 0, 0]
    for as_of in args.dates or [None]:
        for i, n in enumerate(check(cfg, as_of)):
            totals[i] += n
    ok, err, bad = totals
    print(f"\n{ok} ok, {err} error results, {bad} malformed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
