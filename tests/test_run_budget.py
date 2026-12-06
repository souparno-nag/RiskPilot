"""T7.1: the whole-run budget (Design §17.1) and the streamed run (`graph.stream`).

The graph on fake prices with the scripted `TickerLLM`. The budget tests use
a fake clock that each LLM call advances by a scripted cost, so "the writer
took 200 s" is exact and instant. No network, no real LLM.
"""

from __future__ import annotations

import threading
import time

import pytest
from test_correction import fake_guardrail  # noqa: F401  (fixture)
from test_fanout import AS_OF, CRASHED, TickerLLM, cfg, make_fetch, no_network  # noqa: F401  (fixtures)

from riskpilot.graph import build, stream


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class CostlyLLM(TickerLLM):
    """`TickerLLM` whose calls move a fake clock on by ``costs[stage]`` seconds."""

    def __init__(self, clock: FakeClock, **costs: float):
        super().__init__()
        self.clock, self.costs = clock, costs
        self._lock = threading.Lock()

    def call(self, prompt, *, stage, errors=None):
        with self._lock:
            self.clock.now += self.costs.get(stage, 0.0)
        return super().call(prompt, stage=stage, errors=errors)


def run_with(cfg, tmp_path, llm, clock, budget):
    return build.run(cfg, as_of=AS_OF, fetch=make_fetch(tmp_path), llm=llm, budget=budget, clock=clock)


def test_budget_comes_from_config(cfg):
    assert build.budget_seconds(cfg) == cfg.thresholds.investigator.whole_run_budget_seconds == 180


def test_budget_cuts_the_correction_round(cfg, tmp_path, fake_guardrail):
    """Writer and reviewer fit (0 → 100 → 200 s); the failed check's correction
    round would start past 180 s, so the run ends on the checked text, flagged."""
    fake_guardrail(False)
    clock = FakeClock()
    llm = CostlyLLM(clock, commentary=100, reviewer=100)
    final = run_with(cfg, tmp_path, llm, clock, budget=180)

    assert len(llm.commentary_prompts) == 1 and len(llm.reviewer_prompts) == 1
    assert final["final_commentary"] is not None and final["guardrail"].passed is False
    assert final["correction_attempts"] == 0
    assert "the correction round" in final["budget_exhausted"]
    assert final["budget_exhausted"] in final["errors"]
    assert len(final["investigations"]) == len(CRASHED)  # untouched by the budget


def test_budget_stops_before_the_reviewer(cfg, tmp_path, fake_guardrail):
    """The writer ran past the budget: its draft is never reviewed or checked,
    so nothing renders as the final text."""
    fake = fake_guardrail(True)
    clock = FakeClock()
    llm = CostlyLLM(clock, commentary=200)
    final = run_with(cfg, tmp_path, llm, clock, budget=180)

    assert len(llm.commentary_prompts) == 1 and llm.reviewer_prompts == []
    assert final["draft"] is not None
    assert final.get("final_commentary") is None and final.get("guardrail") is None
    assert fake.calls == 0
    assert "the reviewer" in final["budget_exhausted"]


def test_budget_spent_before_investigations(cfg, tmp_path):
    """No time left after the deterministic half: no investigator or writer call;
    each escalated ticker gets a stopped result naming the run budget."""
    clock = FakeClock()
    llm = CostlyLLM(clock)
    final = run_with(cfg, tmp_path, llm, clock, budget=0)

    assert llm.prompts == [] and llm.commentary_prompts == []
    assert sorted(r.ticker for r in final["investigations"]) == sorted(CRASHED)
    for r in final["investigations"]:
        assert r.terminated_by == "error" and "whole-run budget" in r.reasoning
    assert "the commentary writer" in final["budget_exhausted"]
    assert final.get("draft") is None and final["snapshot"] is not None


def test_no_budget_runs_everything(cfg, tmp_path, fake_guardrail):
    fake_guardrail(True)
    clock = FakeClock()
    llm = CostlyLLM(clock, commentary=1000, reviewer=1000)
    final = run_with(cfg, tmp_path, llm, clock, budget=None)
    assert final["guardrail"].passed and "budget_exhausted" not in final


# --------------------------------------------------------------------------
# The streamed run
# --------------------------------------------------------------------------


def drain(handle, until=None) -> list[stream.Event]:
    return list(handle.events(until=until))


def test_stream_view_matches_the_final_state(cfg, tmp_path, fake_guardrail):
    fake_guardrail(True)
    handle = stream.start_run(cfg, as_of=AS_OF, fetch=make_fetch(tmp_path), llm=TickerLLM())
    events = drain(handle)

    assert handle.finished and handle.error is None and events[-1].kind == "done"
    view = handle.view
    assert view["snapshot"] is not None and view["guardrail"].passed
    assert sorted(r.ticker for r in view["investigations"]) == sorted(CRASHED)
    # The metrics finished before any LLM stage: that is what lets the page draw them first.
    order = [n for _, n in handle.timeline]
    assert order.index("compute_risk") < order.index("investigate") < order.index("write_commentary")
    assert order[-1] == "guardrail_check"
    times = [t for t, _ in handle.timeline]
    assert times == sorted(times)
    # Per-stage progress: each investigation reports its tool count, then its result.
    progress = [e.data for e in events if e.kind == "progress"]
    nvda = [p for p in progress if p.get("ticker") == "NVDA"]
    assert any(p.get("tools") == 1 and p.get("max_tools") == 6 for p in nvda)
    assert nvda[-1]["done"] and nvda[-1]["result"].ticker == "NVDA"
    assert {"write_commentary", "review_commentary"} <= {p["stage"] for p in progress}


class BlockingLLM(TickerLLM):
    """The investigator call hangs until ``release`` is set."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()

    def call(self, prompt, *, stage, errors=None):
        if stage == "investigator":
            self.release.wait(10)
        return super().call(prompt, stage=stage, errors=errors)


def test_page_stops_waiting_at_the_budget(cfg, tmp_path, fake_guardrail):
    """A call still in flight at ``until``: the reader stops, with the metrics in
    the view and the run unfinished. The cutoff never comes before the
    deterministic half is done."""
    fake_guardrail(True)
    llm = BlockingLLM()
    handle = stream.start_run(cfg, as_of=AS_OF, fetch=make_fetch(tmp_path), llm=llm)
    start = time.monotonic()
    drain(handle, until=handle.started)  # already past: still waits for the metrics

    assert not handle.finished and handle.deterministic_done()
    assert handle.view["snapshot"] is not None and handle.view["escalated_tickers"]
    assert time.monotonic() - start < 10  # did not wait for the hung call

    llm.release.set()
    drain(handle)
    assert handle.finished and handle.view["guardrail"] is not None


def test_a_failing_run_is_reported_not_raised(cfg, tmp_path, monkeypatch):
    from riskpilot.graph import nodes

    def broken(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(nodes.risk, "compute_snapshot", broken)
    handle = stream.start_run(cfg, as_of=AS_OF, fetch=make_fetch(tmp_path))
    events = drain(handle)
    assert handle.finished and isinstance(handle.error, RuntimeError)
    assert [e.kind for e in events][-2:] == ["error", "done"]
    assert handle.view.get("panel") is not None  # what finished before the failure stays


@pytest.mark.parametrize("budget", [None, 180])
def test_stream_sets_the_run_deadline(cfg, tmp_path, budget):
    clock = FakeClock()
    clock.now = 50.0
    handle = stream.start_run(cfg, as_of=AS_OF, fetch=make_fetch(tmp_path), budget=budget, clock=clock)
    drain(handle)
    assert handle.run_deadline == (None if budget is None else 230.0)
    assert handle.view["run_deadline"] == handle.run_deadline
