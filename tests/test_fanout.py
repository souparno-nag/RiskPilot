"""T5.2: the Send fan-out to the investigator (Design §12.0 "Runtime fan-out").

Offline: fake prices through `market_data.fetch_panel`, and a scripted fake
LLM. No network, no API key.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re

import numpy as np
import pandas as pd
import pytest
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from riskpilot.adapters import market_data as md
from riskpilot.adapters.config_loader import load_config
from riskpilot.adapters.llm import LLMResponse
from riskpilot.core import diagnostics
from riskpilot.graph.build import build_graph, format_result, initial_state, run
from riskpilot.graph.routers import escalation_router
from riskpilot.graph.state import RiskPilotState
from riskpilot.graph.subgraph import build_investigator
from riskpilot.models import InvestigationResult

AS_OF = dt.date(2026, 11, 27)  # Friday
NOW = dt.datetime(2026, 11, 27, 22, 0, tzinfo=dt.timezone.utc)  # after the close
CRASHED = {"NVDA", "JPM", "XOM"}
MODEL = "test/scripted-model"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests
    import yfinance

    def boom(*a, **k):
        raise AssertionError("test tried to reach the network")

    monkeypatch.setattr(yfinance, "download", boom)
    monkeypatch.setattr(yfinance, "Ticker", boom)
    monkeypatch.setattr(requests, "post", boom)
    monkeypatch.setattr(requests.Session, "request", boom)


@pytest.fixture(scope="module")
def cfg():
    return load_config(benchmark_probe=lambda t: True)


class Downloader:
    """Seeded business-day prices; every ticker in ``crash`` drops 25% on the last close."""

    def __init__(self, crash=()):
        self.crash = set(crash)

    def __call__(self, tickers, start, end):
        out = {}
        for t in tickers:
            idx = pd.bdate_range(start, end)
            rng = np.random.default_rng(sum(map(ord, t)))
            prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
            if t in self.crash:
                prices[-1] *= 0.75
            volume = 1e6 * np.exp(rng.normal(0, 0.2, len(idx)))
            out[t] = pd.DataFrame({"adj_close": prices, "volume": volume}, index=idx)
        return out


def make_fetch(cache_dir, crash=CRASHED):
    downloader = Downloader(crash)

    def fetch(cfg, *, as_of, refresh=False):
        return md.fetch_panel(
            cfg, as_of=as_of, refresh=refresh, cache_dir=cache_dir, downloader=downloader, clock=lambda: NOW
        )

    return fetch


def reply(obj) -> LLMResponse:
    return LLMResponse(json.dumps(obj), obj, MODEL, 100, 20, 0.0, 1)


class TickerLLM:
    """Per ticker: call ``recompute_vol`` on the crash day, then conclude.

    Branches run in parallel threads, so each reply depends only on its
    prompt: the ticker it names and whether evidence has arrived yet.
    ``raise_for`` tickers raise, as an unexpected bug inside one branch would.
    """

    model = MODEL

    def __init__(self, raise_for=(), reasoning=None):
        self.raise_for = set(raise_for)
        self.reasoning = reasoning  # default: the ticker
        self.prompts: list[str] = []  # investigator prompts
        self.commentary_prompts: list[str] = []
        self.reviewer_prompts: list[str] = []

    def call(self, prompt, *, stage, errors=None):
        if stage == "commentary":  # T6.1: the writer, once per run
            self.commentary_prompts.append(prompt)
            return reply(commentary_reply(prompt))
        if stage == "reviewer":  # T6.3: the reviewer, once per run
            self.reviewer_prompts.append(prompt)
            return reply({"verdict": "affirm", "reasoning": "fine"})
        self.prompts.append(prompt)
        ticker = re.search(r"investigating why (\S+) was flagged", prompt).group(1)
        if ticker in self.raise_for:
            raise RuntimeError(f"scripted crash for {ticker}")
        common = {"working_hypothesis": "idiosyncratic", "working_confidence": "medium",
                  "reasoning": self.reasoning or ticker}  # fmt: skip
        if "(none yet)" in prompt:
            args = {"ticker": ticker, "date": AS_OF.isoformat()}
            return reply({"action": "call_tool", "tool": "recompute_vol", "args": args, **common})
        return reply({"action": "conclude", **common})


def commentary_reply(prompt: str) -> dict:
    """A writer reply that passes the guardrail: each investigated ticker states
    its hypothesis and cites its recompute_vol ratio (a figure only a tool returned)."""
    data = json.loads(prompt.split("\nDATA\n", 1)[1].split("\n\nESCALATED:")[0])
    per_asset = {}
    for t, a in data["per_asset"].items():
        inv = a.get("investigation")
        if inv and not inv["evidence"]:
            per_asset[t] = f"{t}: the investigation was inconclusive."
        elif inv:
            ratio = inv["evidence"][0]["result"]["ratio_20d"]
            per_asset[t] = (f"{t}: the investigation found the move {inv['hypothesis']}, "
                            f"with 20-day volatility at {ratio}x its baseline.")  # fmt: skip
        else:
            per_asset[t] = f"{t}."
    return {"portfolio_summary": "Portfolio.", "per_asset": per_asset}


@pytest.fixture(scope="module")
def deterministic(cfg, tmp_path_factory):
    """The final state of a run without an LLM: escalations written, nothing dispatched."""
    return run(cfg, as_of=AS_OF, fetch=make_fetch(tmp_path_factory.mktemp("cache")))


@pytest.fixture(scope="module")
def investigated(cfg, tmp_path_factory):
    """A full run with investigations, and every node update streamed along the way."""
    llm = TickerLLM()
    graph = build_graph(cfg, fetch=make_fetch(tmp_path_factory.mktemp("cache")), llm=llm)
    updates = list(graph.stream(initial_state(cfg, AS_OF), stream_mode="updates"))
    final = graph.invoke(initial_state(cfg, AS_OF))
    return updates, final, llm


def by_ticker(results: list[InvestigationResult]) -> dict[str, InvestigationResult]:
    return {r.ticker: r for r in results}


# --------------------------------------------------------------------------
# Named tests (tasks.md T5.2, design §15)
# --------------------------------------------------------------------------


def test_send_fanout_count(cfg, deterministic, investigated):
    """3 escalated tickers → 3 Send dispatches → 3 results merged."""
    assert set(deterministic["escalated_tickers"]) == CRASHED

    sends = escalation_router(deterministic, cfg)
    assert len(sends) == 3
    assert all(isinstance(s, Send) and s.node == "investigate" for s in sends)

    updates, final, _ = investigated
    assert sum("investigate" in u for u in updates) == 3
    assert len(final["investigations"]) == 3


def test_investigations_reducer_merges(cfg, investigated, tmp_path):
    """Parallel results accumulate: each branch's own, none overwritten."""
    _, final, _ = investigated
    results = by_ticker(final["investigations"])
    assert set(results) == CRASHED
    for ticker, r in results.items():
        assert r.terminated_by == "concluded" and r.n_iterations == 1
        (call,) = r.evidence_chain  # its own evidence, not another branch's
        assert call.tool == "recompute_vol" and call.args["ticker"] == ticker
        assert call.error is None
        assert r.reasoning == ticker

    # An earlier entry survives too: the reducer appends, never replaces.
    earlier = dataclasses.replace(results["NVDA"], ticker="EARLIER")
    graph = build_graph(cfg, fetch=make_fetch(tmp_path), llm=TickerLLM())
    out = graph.invoke({**initial_state(cfg, AS_OF), "investigations": [earlier]})
    assert out["investigations"][0] is earlier
    assert {r.ticker for r in out["investigations"][1:]} == CRASHED


def test_parallel_investigations_no_update_conflict(cfg, deterministic, investigated):
    """3 concurrent branches finish cleanly; investigate writes only ``investigations``."""
    updates, final, _ = investigated
    writes = [u["investigate"] for u in updates if "investigate" in u]
    assert len(writes) == 3
    assert all(set(w) == {"investigations"} for w in writes)
    assert all(len(w["investigations"]) == 1 for w in writes)
    # Parent context is untouched by the branches.
    assert final["snapshot"].as_of == AS_OF and final["errors"] == []
    assert not {"ticker", "evidence", "result", "iteration"} & set(final)

    # The wrapper is what makes this work: the compiled subgraph added as the
    # node itself writes snapshot/returns/panel/backtest back from every
    # branch, and those keys have no reducer.
    g = StateGraph(RiskPilotState)
    g.add_node("select_escalations", lambda s: {})
    g.add_node("investigate", build_investigator(cfg, TickerLLM()))
    g.add_edge(START, "select_escalations")
    g.add_conditional_edges("select_escalations", lambda s: escalation_router(s, cfg), ["investigate"])
    g.add_edge("investigate", END)
    with pytest.raises(InvalidUpdateError):
        g.compile().invoke(deterministic)


def test_escalated_tickers_populated(cfg, deterministic, investigated):
    """``escalated_tickers`` is exactly what the router dispatches."""
    assert deterministic["escalated_tickers"] == [e.ticker for e in deterministic["escalations"]]
    sends = escalation_router(deterministic, cfg)
    assert [s.arg["ticker"] for s in sends] == deterministic["escalated_tickers"]

    _, final, _ = investigated
    assert sorted(r.ticker for r in final["investigations"]) == sorted(final["escalated_tickers"])


def test_all_tools_runnable_from_send_payload(cfg, deterministic):
    """Every tool runs, without error, against the exact dict the router dispatches."""
    sends = escalation_router(deterministic, cfg)
    assert sends
    as_of = AS_OF.isoformat()
    llm_values = {"date": as_of, "window": 20}
    for send in sends:
        payload = send.arg
        ran = set()
        for name, spec in diagnostics.TOOLS.items():
            args = {a: payload["ticker"] if a == "ticker" else llm_values[a] for a in spec.llm_args}
            call = diagnostics.call_tool(name, args, payload)
            assert call.error is None, (payload["ticker"], name, call.result_values)
            ran.add(name)
        assert ran == set(diagnostics.TOOLS) and len(ran) == 8


# --------------------------------------------------------------------------
# The payload contract
# --------------------------------------------------------------------------


def test_send_payload_carries_context(cfg, deterministic):
    inv = cfg.thresholds.investigator
    escalations = {e.ticker: e for e in deterministic["escalations"]}
    for send in escalation_router(deterministic, cfg):
        p = send.arg
        e = escalations[p["ticker"]]
        assert p["trigger"] is e.trigger and p["priority"] == e.priority
        # Shared by reference, not copied.
        for key in ("snapshot", "returns", "panel", "backtest"):
            assert p[key] is deterministic[key]
        assert set(diagnostics.CONTEXT_KEYS) <= set(p)
        assert p["peers"] == list(inv.peer_map[p["ticker"]])
        assert p["benchmark"] == inv.benchmark_ticker
        assert list(p["returns"].columns) == list(cfg.universe)  # full universe
        assert p["panel"].volume is deterministic["panel"].volume  # volume reaches the payload
        assert (p["evidence"], p["iteration"], p["called_signatures"]) == ([], 0, [])


def test_no_escalation_ends_without_dispatch(cfg, tmp_path):
    llm = TickerLLM()
    graph = build_graph(cfg, fetch=make_fetch(tmp_path, crash=()), llm=llm)
    names = [n for u in graph.stream(initial_state(cfg, AS_OF), stream_mode="updates") for n in u]
    final = graph.invoke(initial_state(cfg, AS_OF))

    if final["escalations"]:  # random data may still escalate on a backtest
        pytest.skip("seeded data escalated without a crash")
    assert escalation_router(final, cfg) == "write_commentary"
    assert names[-4:] == ["select_escalations", "write_commentary", "review_commentary", "guardrail_check"]
    assert "investigate" not in names
    assert final["investigations"] == [] and llm.prompts == []
    assert final["draft"] is not None and "INVESTIGATED: none" in llm.commentary_prompts[-1]


def test_without_llm_nothing_is_dispatched(deterministic):
    assert deterministic["escalations"] and deterministic["investigations"] == []


def test_one_failed_investigation_does_not_stop_the_others(cfg, tmp_path):
    graph = build_graph(cfg, fetch=make_fetch(tmp_path), llm=TickerLLM(raise_for={"JPM"}))
    final = graph.invoke(initial_state(cfg, AS_OF))

    results = by_ticker(final["investigations"])
    assert set(results) == CRASHED
    failed = results["JPM"]
    assert failed.terminated_by == "error" and failed.hypothesis == "inconclusive"
    assert "Investigation unavailable" in failed.reasoning and "scripted crash" in failed.reasoning
    assert all(results[t].terminated_by == "concluded" for t in CRASHED - {"JPM"})


def test_format_result_lists_investigations(investigated):
    _, final, _ = investigated
    text = format_result(final)
    assert "Investigations: 3" in text
    assert all(t in text.split("Investigations: 3")[1] for t in CRASHED)


def test_graph_logs_each_parallel_investigation(cfg, tmp_path):
    from riskpilot.adapters.investigation_log import InvestigationLog

    log = InvestigationLog(tmp_path / "investigator_log.jsonl")
    run(cfg, as_of=AS_OF, fetch=make_fetch(tmp_path / "cache"), llm=TickerLLM(), investigation_log=log)
    records = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert sorted(r["ticker"] for r in records) == sorted(CRASHED)
    assert all(r["as_of"] == AS_OF.isoformat() and r["terminated_by"] == "concluded" for r in records)
    assert all(r["evidence_chain"][0]["args"]["ticker"] == r["ticker"] for r in records)


def test_writer_runs_once_after_all_investigations(cfg, tmp_path):
    """T6.1: one draft per run, written from every investigation's findings but
    never from the Investigator's prose."""
    llm = TickerLLM(reasoning="Broad market turbulence: the COVID-19 crash.")
    graph = build_graph(cfg, fetch=make_fetch(tmp_path), llm=llm)
    names = [n for u in graph.stream(initial_state(cfg, AS_OF), stream_mode="updates") for n in u]

    assert names.count("investigate") == len(CRASHED)
    assert names.count("write_commentary") == 1
    assert names[-3:] == ["write_commentary", "review_commentary", "guardrail_check"]
    (prompt,) = llm.commentary_prompts
    assert len(llm.reviewer_prompts) == 1  # T6.3: one review, of the one draft
    data = json.loads(prompt.split("\nDATA\n", 1)[1].split("\n\nESCALATED:")[0])
    for t in CRASHED:
        inv = data["per_asset"][t]["investigation"]
        assert (inv["hypothesis"], inv["confidence"], inv["terminated_by"]) == (
            "idiosyncratic", "medium", "concluded",
        )  # fmt: skip
        assert [e["tool"] for e in inv["evidence"]] == ["recompute_vol"]
        assert "vol_20d" in inv["evidence"][0]["result"]
    assert "COVID" not in prompt and "turbulence" not in prompt and '"reasoning"' not in prompt
    assert "INVESTIGATED: " + ", ".join(f"{t} (idiosyncratic)" for t in sorted(CRASHED, key=cfg.portfolio_tickers.index)) in prompt

    final = graph.invoke(initial_state(cfg, AS_OF))
    assert set(final["draft"].per_asset) == set(cfg.portfolio_tickers)
    assert "reviewer: affirm; guardrail:" in format_result(final)


def test_graph_logs_the_review(cfg, tmp_path):
    """T6.3: one reviewer_log line per run, with the guardrail on draft and final text."""
    from riskpilot.adapters.review_log import ReviewLog

    log = ReviewLog(tmp_path / "reviewer_log.jsonl")
    final = run(cfg, as_of=AS_OF, fetch=make_fetch(tmp_path / "cache"), llm=TickerLLM(), review_log=log)
    (record,) = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert record["verdict"] == final["review"].verdict == "affirm"
    assert record["as_of"] == AS_OF.isoformat()
    assert record["final_guardrail"]["passed"] == final["guardrail"].passed
    assert final["final_commentary"]["portfolio_summary"] == final["draft"].portfolio_summary
