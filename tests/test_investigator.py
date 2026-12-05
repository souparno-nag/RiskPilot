"""T5.1: investigator subgraph loop mechanics (Design §12.0, §9.1).

The LLM is a scripted fake in every test: no network, no API key. The tools
are the real ones from `core/diagnostics.py`, run on synthetic data.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from riskpilot.adapters.config_loader import load_config
from riskpilot.adapters.llm import LLMResponse
from riskpilot.core import diagnostics
from riskpilot.core.backtest import run_backtests
from riskpilot.core.returns import log_returns
from riskpilot.graph.subgraph import build_investigator, call_signature, label_efficiency
from riskpilot.models import InvestigationResult, MarketPanel, ToolCall

AS_OF = dt.date(2020, 3, 20)
TICKERS = ["AAPL", "MSFT", "SPY"]
MODEL = "test/scripted-model"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests

    def boom(*a, **k):
        raise AssertionError("test tried to make an HTTP request")

    monkeypatch.setattr(requests, "post", boom)
    monkeypatch.setattr(requests.Session, "request", boom)


@pytest.fixture(scope="module")
def cfg():
    return load_config(benchmark_probe=lambda t: True)


@pytest.fixture(scope="module")
def payload():
    """What the T5.2 ``Send`` dispatches for one escalated ticker."""
    idx = pd.bdate_range(end=AS_OF, periods=760)
    rng = np.random.default_rng(7)
    market = rng.normal(0, 0.01, len(idx))
    px = pd.DataFrame(
        {t: 100 * np.exp(np.cumsum(0.7 * market + rng.normal(0, 0.008, len(idx)))) for t in TICKERS},
        index=idx,
    )
    vol = pd.DataFrame({t: 1e6 * np.exp(rng.normal(0, 0.2, len(idx))) for t in TICKERS}, index=idx)
    panel = MarketPanel(
        adj_close=px,
        volume=vol,
        portfolio_tickers=["AAPL", "MSFT"],
        context_tickers=["SPY"],
        as_of=AS_OF,
        fetched_at=dt.datetime(2020, 3, 21, 12),
        last_data_date=AS_OF,
        unavailable={},
    )
    returns = log_returns(px)
    backtest = run_backtests(
        returns,
        ["AAPL", "MSFT"],
        window=250,
        lookback_days=504,
        confidence=0.95,
        kupiec_alpha=0.05,
        christoffersen_alpha=0.05,
        min_breaches_for_conclusive=5,
        low_power_breach_threshold=25,
    )
    return {
        "ticker": "AAPL",
        "trigger": {"source": "anomaly_high", "observed_on": "2020-03-18"},
        "priority": "medium",
        "panel": panel,
        "returns": returns,
        "backtest": backtest,
        "peers": ["MSFT"],
        "benchmark": "SPY",
        "evidence": [],
        "iteration": 0,
        "called_signatures": [],
    }


class ScriptedLLM:
    """Plays back ``turns`` in order (``None`` = a failed call); then repeats ``then``.

    ``then`` is a function of the turn number, so an always-call-tool mock
    can keep asking for something new forever.
    """

    model = MODEL

    def __init__(self, *turns, then=None):
        self.turns, self.then = list(turns), then
        self.prompts: list[str] = []

    def call(self, prompt, *, stage, errors=None):
        assert stage == "investigator"
        n = len(self.prompts)
        self.prompts.append(prompt)
        if n < len(self.turns):
            turn = self.turns[n]
        elif self.then is not None:
            turn = self.then(n)
        else:
            raise AssertionError(f"script exhausted at turn {n}")
        if turn is None:
            if errors is not None:
                errors.append("investigator: scripted failure")
            return None
        content = turn if isinstance(turn, str) else json.dumps(turn)
        return LLMResponse(
            content=content,
            parsed=turn if isinstance(turn, dict) else None,
            model=MODEL,
            prompt_tokens=100,
            completion_tokens=20,
            latency_s=0.0,
            attempts=1,
        )


def tool(name, args, hypothesis="inconclusive", confidence="low"):
    return {
        "action": "call_tool",
        "tool": name,
        "args": args,
        "working_hypothesis": hypothesis,
        "working_confidence": confidence,
        "reasoning": f"checking {name}",
    }


def conclude(hypothesis="market_wide", confidence="medium", reasoning="benchmark moved too"):
    return {
        "action": "conclude",
        "working_hypothesis": hypothesis,
        "working_confidence": confidence,
        "reasoning": reasoning,
    }


def distinct_call(n):
    """A different valid tool call every turn: recompute_vol walking back a day."""
    day = pd.Timestamp("2020-03-18") - pd.offsets.BDay(n)
    return tool("recompute_vol", {"ticker": "AAPL", "date": day.date().isoformat()})


def run(cfg, payload, llm) -> tuple[InvestigationResult, dict]:
    graph = build_investigator(cfg, llm)
    final = graph.invoke(
        dict(payload), config={"recursion_limit": cfg.thresholds.investigator.recursion_limit}
    )
    return final["result"], final


@pytest.fixture
def spy_tools(monkeypatch):
    """Counts the real dispatches through `diagnostics.call_tool`."""
    calls: list[tuple[str, dict]] = []
    real = diagnostics.call_tool

    def spy(name, args, state):
        calls.append((name, args))
        return real(name, args, state)

    monkeypatch.setattr(diagnostics, "call_tool", spy)
    return calls


# --------------------------------------------------------------------------
# Named tests (tasks.md T5.1, design §15)
# --------------------------------------------------------------------------


def test_investigator_respects_iteration_cap(cfg, payload, spy_tools):
    """An LLM that never concludes still stops, at max_iterations, cleanly."""
    cap = cfg.thresholds.investigator.max_iterations
    assert cap == 6
    llm = ScriptedLLM(then=distinct_call)

    result, final = run(cfg, payload, llm)

    assert isinstance(result, InvestigationResult)
    assert result.terminated_by == "iteration_cap"  # a normal outcome, not "error"
    assert result.n_iterations == cap
    assert len(result.evidence_chain) == cap
    assert len(spy_tools) == cap
    assert len(llm.prompts) == cap  # no LLM call once the cap is reached
    assert final.get("error") is None
    assert all(c.error is None for c in result.evidence_chain)
    assert result.hypothesis == "inconclusive" and result.confidence == "low"
    assert "Iteration cap reached after 6 tool calls" in result.reasoning
    assert result.model == MODEL


def test_iteration_cap_scales_with_config(cfg, payload):
    capped = dataclasses.replace(
        cfg,
        thresholds=dataclasses.replace(
            cfg.thresholds,
            investigator=dataclasses.replace(cfg.thresholds.investigator, max_iterations=2),
        ),
    )
    llm = ScriptedLLM(then=distinct_call)
    result, _ = run(capped, payload, llm)
    assert (result.terminated_by, result.n_iterations, len(llm.prompts)) == ("iteration_cap", 2, 2)


def test_investigator_no_repeat_calls(cfg, payload, spy_tools):
    """Same tool+args 3× → the third gets the repeat note and doesn't run."""
    args = {"ticker": "AAPL", "date": "2020-03-18"}
    llm = ScriptedLLM(
        tool("recompute_vol", args),
        tool("recompute_vol", args),
        tool("recompute_vol", args),
        conclude(),
    )

    result, final = run(cfg, payload, llm)

    assert spy_tools == [("recompute_vol", args)] * 2  # third never dispatched
    first, second, third = result.evidence_chain
    assert first.error is None and second.error is None
    assert second.result_values == first.result_values
    assert third.error == "repeat_call"
    assert third.tool == "recompute_vol" and third.args == args
    assert "Already called 2×" in third.result_summary
    assert third.result_values["error"] == "repeat_call"
    # The refusal still costs an iteration; only real runs are signatures.
    assert result.n_iterations == 3
    assert final["called_signatures"] == [call_signature("recompute_vol", args)] * 2
    # The LLM read the refusal before concluding.
    assert "repeat_call" in llm.prompts[3]
    assert result.terminated_by == "concluded"


def test_investigator_terminates_on_conclude(cfg, payload, spy_tools):
    llm = ScriptedLLM(
        tool("compare_to_benchmark", {"ticker": "AAPL", "date": "2020-03-18"}),
        conclude("market_wide", "high", "SPY moved as much as AAPL"),
    )

    result, final = run(cfg, payload, llm)

    assert result.terminated_by == "concluded"
    assert (result.hypothesis, result.confidence) == ("market_wide", "high")
    assert result.reasoning == "SPY moved as much as AAPL"
    assert result.n_iterations == 1
    assert [c.tool for c in result.evidence_chain] == ["compare_to_benchmark"]
    assert len(llm.prompts) == 2 and len(spy_tools) == 1
    assert result.ticker == "AAPL" and result.model == MODEL


def test_conclude_on_first_turn_runs_no_tools(cfg, payload, spy_tools):
    result, _ = run(cfg, payload, ScriptedLLM(conclude("inconclusive", "low")))
    assert result.terminated_by == "concluded"
    assert result.evidence_chain == [] and result.n_iterations == 0 and spy_tools == []


def test_evidence_chain_ordering(cfg, payload):
    """The reducer keeps calls in the order the LLM made them, errors included."""
    calls = [
        ("check_volume_profile", {"ticker": "AAPL", "date": "2020-03-18"}),
        ("decompose_drawdown", {"ticker": "AAPL", "window": 60}),
        ("check_breach_clustering", {"ticker": "AAPL"}),
        ("compare_to_benchmark", {"ticker": "AAPL", "date": "2020-03-18"}),
        ("check_peer_correlation", {"ticker": "AAPL", "window": 20}),
    ]
    llm = ScriptedLLM(*(tool(n, a) for n, a in calls), conclude())

    result, final = run(cfg, payload, llm)

    assert [(c.tool, c.args) for c in result.evidence_chain] == calls
    assert all(c.error is None for c in result.evidence_chain)
    assert [c.tool for c in final["evidence"]] == [n for n, _ in calls]
    # Each turn's prompt shows exactly the evidence gathered before it.
    for turn, prompt in enumerate(llm.prompts):
        for i, (name, _) in enumerate(calls):
            assert (f"[{i + 1}] {name}" in prompt) == (i < turn)


def test_changed_hypothesis_labels(cfg, payload):
    """Hypothesis changes only after reading call 2 → call 2 True, others False,
    the last call before the cap None."""
    hyps = ["idiosyncratic", "idiosyncratic", "market_wide", "market_wide", "market_wide", "market_wide"]

    def turn(n):
        return {**distinct_call(n), "working_hypothesis": hyps[n], "working_confidence": "medium"}

    result, final = run(cfg, payload, ScriptedLLM(then=turn))

    assert result.terminated_by == "iteration_cap"
    assert [c.changed_hypothesis for c in result.evidence_chain] == [
        False, True, False, False, False, None,
    ]  # fmt: skip
    # tool_node leaves the label unset; only the result carries it.
    assert all(c.changed_hypothesis is None for c in final["evidence"])
    assert final["hypothesis_trace"] == [(h, "medium") for h in hyps]
    assert result.hypothesis == "market_wide"


# --------------------------------------------------------------------------
# Error paths (design §17)
# --------------------------------------------------------------------------


def test_unknown_tool_goes_to_evidence_and_loop_continues(cfg, payload, spy_tools):
    llm = ScriptedLLM(
        tool("fetch_twitter_sentiment", {"ticker": "AAPL"}),
        tool("recompute_vol", {"ticker": "AAPL", "date": "2020-03-18"}),
        conclude(),
    )

    result, _ = run(cfg, payload, llm)

    bad, good = result.evidence_chain
    assert bad.error == "unknown_tool" and bad.tool == "fetch_twitter_sentiment"
    assert bad.result_values["error"] == "unknown_tool"
    assert good.error is None and good.tool == "recompute_vol"
    assert "unknown_tool" in llm.prompts[1]  # the LLM saw the error
    assert result.terminated_by == "concluded" and result.n_iterations == 2


@pytest.mark.parametrize(
    "turn, code",
    [
        ({"action": "call_tool", "args": {"ticker": "AAPL"}}, "unknown_tool"),  # no tool name
        (tool("recompute_vol", {"ticker": "AAPL"}), "bad_args"),  # missing date
        (tool("recompute_vol", {"ticker": "AAPL", "date": "2020-03-18", "returns": [0.1]}), "bad_args"),
        (tool("recompute_vol", "AAPL"), "bad_args"),  # args not an object
    ],
)
def test_bad_tool_requests_become_error_evidence(cfg, payload, turn, code):
    result, _ = run(cfg, payload, ScriptedLLM(turn, conclude()))
    (call,) = result.evidence_chain
    assert call.error == code
    assert result.terminated_by == "concluded"


def test_llm_failure_ends_with_error(cfg, payload, spy_tools):
    llm = ScriptedLLM(tool("decompose_drawdown", {"ticker": "AAPL", "window": 60}, "market_wide", "high"), None)

    result, final = run(cfg, payload, llm)

    assert result.terminated_by == "error"
    # Unlike a timeout, a failed call doesn't keep the working hypothesis.
    assert (result.hypothesis, result.confidence) == ("inconclusive", "low")
    assert "scripted failure" in result.reasoning
    assert len(result.evidence_chain) == 1 and result.n_iterations == 1
    assert "scripted failure" in final["error"]


@pytest.mark.parametrize("reply", ["not json at all", {"action": "think_harder"}])
def test_unusable_reply_ends_with_error(cfg, payload, reply):
    result, _ = run(cfg, payload, ScriptedLLM(reply))
    assert result.terminated_by == "error"
    assert result.evidence_chain == []


def test_invalid_labels_recorded_as_inconclusive(cfg, payload):
    result, _ = run(cfg, payload, ScriptedLLM(conclude("alien_activity", "certain")))
    assert result.terminated_by == "concluded"
    assert (result.hypothesis, result.confidence) == ("inconclusive", "low")
    assert "'alien_activity' is not a valid label" in result.reasoning


def test_label_efficiency_does_not_mutate_evidence():
    call = ToolCall("recompute_vol", {}, "s", {}, None, None)
    labelled = label_efficiency([call, call], [("a", "low"), ("b", "low")])
    assert [c.changed_hypothesis for c in labelled] == [True, None]
    assert call.changed_hypothesis is None


# --------------------------------------------------------------------------
# Prompt (T5.3, prompts/investigator.txt)
# --------------------------------------------------------------------------


def snapshot_stub():
    return type("Snap", (), {"as_of": AS_OF})()


def test_prompt_comes_from_the_file_and_fills_every_placeholder(cfg, payload):
    from riskpilot.graph.subgraph import PROMPT_PATH, render_prompt

    state = {**payload, "snapshot": snapshot_stub()}
    prompt = render_prompt(state, max_iterations=6)

    assert PROMPT_PATH.name == "investigator.txt" and PROMPT_PATH.exists()
    for name in ("ticker", "as_of", "benchmark", "peers", "trigger", "evidence", "tools",
                 "iteration", "max", "remaining"):  # fmt: skip
        assert "{" + name + "}" in PROMPT_PATH.read_text()
        assert "{" + name + "}" not in prompt
    assert "investigating why AAPL was flagged" in prompt
    assert "Run date (as_of): 2020-03-20" in prompt
    assert "Benchmark: SPY. Configured peers of AAPL: MSFT." in prompt
    assert "Iteration 0 of 6. 6 calls remain." in prompt
    assert all(f"- {name}(" in prompt for name in diagnostics.TOOLS)
    assert '{"action": "call_tool"|"conclude"' in prompt  # literal JSON braces survive


def test_prompt_states_inconclusive_is_a_correct_answer(payload):
    from riskpilot.graph.subgraph import HYPOTHESES, render_prompt

    prompt = render_prompt(payload, max_iterations=6)
    assert "INCONCLUSIVE IS A CORRECT ANSWER" in prompt
    assert "Do not cite any number that does not appear in EVIDENCE" in prompt
    assert all(f"  {h}" in prompt for h in HYPOTHESES)


def test_prompt_does_not_expand_placeholders_inside_evidence(payload):
    from riskpilot.graph.subgraph import render_prompt

    sneaky = ToolCall("recompute_vol", {"ticker": "{ticker}"}, "summary with {remaining}", {}, None, "bad_args")
    prompt = render_prompt({**payload, "evidence": [sneaky]}, max_iterations=6)
    assert '{"ticker": "{ticker}"}' in prompt and "summary with {remaining}" in prompt


def test_trigger_is_summarized_without_breach_dates(payload):
    from riskpilot.graph.subgraph import format_trigger
    from riskpilot.models import AnomalyRecord

    record = AnomalyRecord("AAPL", dt.date(2020, 3, 16), "zscore", "return", -0.129, -4.8, "high", "both")
    bt = payload["backtest"]["AAPL"]
    text = format_trigger(
        {"path": "b", "anomaly": record, "backtest": bt, "corroborated": True,
         "iforest_score": -0.72, "iforest_threshold": -0.71}  # fmt: skip
    )
    assert "path (b)" in text and "2020-03-16: return = -0.1290" in text
    assert "-0.720 vs extreme cutoff -0.710" in text
    assert f"{bt.n_breaches} breaches vs {bt.expected_breaches:.1f} expected" in text
    assert "corroborates the anomaly: yes" in text
    assert not any(str(d) in text for d in bt.breach_dates)


# --------------------------------------------------------------------------
# Timeout (T5.3, investigator.timeout_seconds) and the investigate wrapper
# --------------------------------------------------------------------------


def with_timeout(cfg, seconds):
    inv = dataclasses.replace(cfg.thresholds.investigator, timeout_seconds=seconds)
    return dataclasses.replace(cfg, thresholds=dataclasses.replace(cfg.thresholds, investigator=inv))


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_no_llm_call_starts_after_the_deadline(cfg, payload, spy_tools):
    """Each call 'takes' 25 s of a 60 s budget: the 4th never starts; evidence is kept."""
    from riskpilot.graph.nodes import investigate

    clock = FakeClock()

    class SlowLLM(ScriptedLLM):
        def call(self, prompt, *, stage, errors=None):
            clock.now += 25
            return super().call(prompt, stage=stage, errors=errors)

    def turn(n):
        return {**distinct_call(n), "working_hypothesis": "idiosyncratic", "working_confidence": "medium"}

    llm = SlowLLM(then=turn)
    investigator = build_investigator(cfg, llm, clock=clock)
    out = investigate(payload, cfg, investigator, clock=clock)

    (result,) = out["investigations"]
    assert set(out) == {"investigations"}
    assert len(llm.prompts) == 3  # at t = 0, 25, 50; at 75 the budget is spent
    assert result.terminated_by == "error"
    # As on the cap, the latest working hypothesis is kept.
    assert (result.hypothesis, result.confidence) == ("idiosyncratic", "medium")
    assert "timed out" in result.reasoning and "60s" in result.reasoning
    assert len(result.evidence_chain) == 3 and len(spy_tools) == 3  # evidence kept
    assert result.n_iterations == 3


def test_hung_llm_call_is_abandoned_at_the_timeout(cfg, payload):
    """A call that never returns: the wrapper stops waiting and keeps what it had."""
    import threading
    import time

    from riskpilot.graph.nodes import investigate

    release = threading.Event()

    class HangingLLM(ScriptedLLM):
        def call(self, prompt, *, stage, errors=None):
            if len(self.prompts) == 1:  # the second turn hangs
                self.prompts.append(prompt)
                release.wait(10)
                return None
            return super().call(prompt, stage=stage, errors=errors)

    short = with_timeout(cfg, 1)
    llm = HangingLLM({**distinct_call(0), "working_hypothesis": "market_wide", "working_confidence": "medium"})
    try:
        started = time.monotonic()
        out = investigate(payload, short, build_investigator(short, llm))
        elapsed = time.monotonic() - started
    finally:
        release.set()

    (result,) = out["investigations"]
    assert elapsed < 3
    assert (result.hypothesis, result.confidence) == ("market_wide", "medium")
    assert result.terminated_by == "error" and "timed out" in result.reasoning
    assert [c.tool for c in result.evidence_chain] == ["recompute_vol"]
    assert result.model == MODEL


def test_timeout_before_any_reply_is_inconclusive(cfg, payload):
    """No working hypothesis yet: nothing to keep."""
    from riskpilot.graph.nodes import investigate

    readings = iter([0.0])  # the wrapper's start; every later reading is past the deadline

    def clock():
        return next(readings, 100.0)

    llm = ScriptedLLM(then=distinct_call)
    out = investigate(payload, cfg, build_investigator(cfg, llm, clock=clock), clock=clock)

    (result,) = out["investigations"]
    assert llm.prompts == []
    assert result.terminated_by == "error" and "timed out" in result.reasoning
    assert (result.hypothesis, result.confidence) == ("inconclusive", "low")
    assert result.evidence_chain == []


def test_investigate_logs_every_result(cfg, payload, tmp_path):
    from riskpilot.adapters.investigation_log import InvestigationLog
    from riskpilot.graph.nodes import investigate

    log = InvestigationLog(tmp_path / "investigator_log.jsonl")
    llm = ScriptedLLM(
        tool("recompute_vol", {"ticker": "AAPL", "date": "2020-03-18"}, "idiosyncratic", "low"),
        tool("compare_to_benchmark", {"ticker": "AAPL", "date": "2020-03-18"}, "market_wide", "medium"),
        conclude("market_wide", "medium"),
    )
    investigate({**payload, "snapshot": snapshot_stub()}, cfg, build_investigator(cfg, llm), log=log)
    # A failed investigation is logged too.
    broken = ScriptedLLM()  # raises on its first call: script exhausted
    investigate(payload, cfg, build_investigator(cfg, broken), log=log)

    first, second = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert first["ticker"] == "AAPL" and first["as_of"] == "2020-03-20"
    assert (first["hypothesis"], first["confidence"], first["terminated_by"]) == (
        "market_wide", "medium", "concluded",
    )  # fmt: skip
    assert first["n_iterations"] == 2 and first["model"] == MODEL
    assert first["trigger"] == payload["trigger"] and first["priority"] == "medium"
    assert [c["tool"] for c in first["evidence_chain"]] == ["recompute_vol", "compare_to_benchmark"]
    assert [c["changed_hypothesis"] for c in first["evidence_chain"]] == [True, False]
    assert first["evidence_chain"][0]["result_values"]["vol_20d"] > 0
    assert first["hypothesis_trace"] == [
        ["idiosyncratic", "low"], ["market_wide", "medium"], ["market_wide", "medium"],
    ]  # fmt: skip
    assert first["elapsed_s"] >= 0 and first["logged_at"]
    assert second["terminated_by"] == "error" and "unavailable" in second["reasoning"]
