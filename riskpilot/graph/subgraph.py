"""The Risk Investigator subgraph (Design §12.0 "The loop", §9.1).

One instance runs per escalated ticker. Each turn the LLM reads the evidence
so far and either asks for one diagnostic tool or concludes:

    investigator ──call_tool──► tools ──► investigator      ← the cycle
         │
         └──conclude / cap / error──► conclude ──► END

The LLM only chooses: which tool, which ``ticker``/``date``/``window``, and a
hypothesis label. Every figure in the evidence comes from
`diagnostics.call_tool`, which checks the LLM's arguments and injects the
data from state, and never raises. An unknown tool or bad arguments become an
error `ToolCall` in the evidence and the loop goes on (§17).

**Bounds.** ``iteration`` counts tool turns, refusals included. Once it
reaches ``max_iterations`` the investigator node makes no LLM call and the
run concludes with ``terminated_by="iteration_cap"``: a normal outcome, not an
error. The no-repeat guard refuses a tool+args signature already run
``repeat_call_limit`` times, returning a note instead of re-running it.

**Efficiency labels.** ``hypothesis_trace`` gets one entry per LLM turn.
``changed_hypothesis`` is assigned only at conclusion (`label_efficiency`):
evidence[i] was asked for in turn i and first read in turn i+1, so a result
no later turn read stays ``None``.

**Timeout.** When state carries a ``deadline`` (a ``clock()`` reading, set
by the ``investigate`` wrapper), no LLM call starts after it: the run
concludes with ``terminated_by="error"``, keeping the evidence gathered and,
as on the cap, the latest working hypothesis. The wrapper also stops waiting
at the deadline, for a call that hangs.

Nodes take ``(state, cfg, llm)``; `build_investigator` binds ``cfg`` and
``llm`` with ``functools.partial``. ``llm`` is anything with
`LLMClient.call`'s shape; tests pass a scripted fake.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from langgraph.graph import END, StateGraph

from riskpilot.adapters.config_loader import RiskPilotConfig
from riskpilot.adapters.llm import LLMResponse
from riskpilot.core import diagnostics
from riskpilot.graph.state import InvestigationState
from riskpilot.models import AnomalyRecord, BacktestResult, InvestigationResult, ToolCall

__all__ = [
    "HYPOTHESES",
    "CONFIDENCES",
    "LLM",
    "PROMPT_PATH",
    "STAGE",
    "build_investigator",
    "format_trigger",
    "investigation_result",
    "call_signature",
    "conclude_node",
    "investigation_router",
    "investigator_node",
    "label_efficiency",
    "render_prompt",
    "timeout_message",
    "tool_node",
]

HYPOTHESES = ("idiosyncratic", "market_wide", "regime_change", "data_artifact", "inconclusive")
CONFIDENCES = ("low", "medium", "high")
ACTIONS = ("call_tool", "conclude")
STAGE = "investigator"  # the LLM adapter's per-stage label (§12.1)


class LLM(Protocol):
    """`LLMClient.call`'s shape: a response, or ``None`` after appending to ``errors``."""

    def call(self, prompt: Any, *, stage: str, errors: list[str] | None = None) -> LLMResponse | None: ...


# --------------------------------------------------------------------------
# Prompt (prompts/investigator.txt, design §12.0)
# --------------------------------------------------------------------------

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "investigator.txt"
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _template() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def _tool_schema() -> str:
    return "\n".join(
        f"- {s.name}({', '.join(s.llm_args)}): {s.description}" for s in diagnostics.TOOLS.values()
    )


def _format_evidence(evidence: list[ToolCall]) -> str:
    if not evidence:
        return "(none yet)"
    lines = []
    for i, call in enumerate(evidence, 1):
        args = json.dumps(call.args, sort_keys=True, default=str)
        flag = f" [error: {call.error}]" if call.error else ""
        lines.append(f"[{i}] {call.tool} {args}{flag}\n    {call.result_summary}")
    return "\n".join(lines)


_PATHS = {
    "a": "a confirmed univariate anomaly",
    "b": "an extreme isolation-forest score",
    "c": "a VaR backtest failure",
}


def format_trigger(trigger: dict) -> str:
    """The escalation trigger as a few readable lines (§11.3).

    Only the fields that say why the ticker escalated: not the backtest's
    breach dates, which `check_breach_clustering` returns if asked.
    """
    lines = []
    path = trigger.get("path")
    if path in _PATHS:
        lines.append(f"Escalated by path ({path}): {_PATHS[path]}.")
    a = trigger.get("anomaly")
    if isinstance(a, AnomalyRecord):
        lines.append(
            f"Anomaly on {a.observed_on}: {a.metric} = {a.value:.4f}, score {a.score:+.3f} "
            f"({a.method}), severity {a.severity}, detectors agreeing: {a.agreement}."
        )
    if "iforest_score" in trigger:
        lines.append(
            f"Isolation-forest score {trigger['iforest_score']:+.3f} vs extreme cutoff "
            f"{trigger['iforest_threshold']:+.3f} (lower = more anomalous)."
        )
    bt = trigger.get("backtest")
    if isinstance(bt, BacktestResult):
        lines.append(
            f"95% VaR backtest: {bt.status}, {bt.n_breaches} breaches vs "
            f"{bt.expected_breaches:.1f} expected over {bt.n_days} days, "
            f"breaches {'independent' if bt.independent else 'clustered'}."
        )
    if "corroborated" in trigger:
        lines.append(f"Backtest corroborates the anomaly: {'yes' if trigger['corroborated'] else 'no'}.")
    if not lines:
        return json.dumps(trigger, sort_keys=True, default=str)
    return "\n".join(lines)


def render_prompt(state: InvestigationState, *, max_iterations: int) -> str:
    """The investigator prompt for the current turn, from ``prompts/investigator.txt``.

    One pass over the template's ``{name}`` placeholders, so the JSON braces
    in it stay literal and nothing substituted is read as a placeholder.
    """
    iteration = state.get("iteration", 0)
    snapshot = state.get("snapshot")
    trigger = state.get("trigger") or {}
    peers = state.get("peers") or []
    values = {
        "ticker": state["ticker"],
        "as_of": str(snapshot.as_of) if snapshot is not None else "unknown",
        "benchmark": state.get("benchmark") or "none",
        "peers": ", ".join(peers) if peers else "none configured",
        "trigger": format_trigger(trigger) if isinstance(trigger, dict) else str(trigger),
        "evidence": _format_evidence(state.get("evidence", [])),
        "tools": _tool_schema(),
        "iteration": str(iteration),
        "max": str(max_iterations),
        "remaining": str(max_iterations - iteration),
    }
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), _template())


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------


def _label(value: Any) -> str:
    return "" if value is None else str(value).strip().lower()


def _stop(error: str | None = None, **update) -> dict:
    """An update that sends the router to ``conclude`` (no tool this turn)."""
    out = {"pending_tool": None, "pending_args": None, **update}
    if error is not None:
        out["error"] = error
    return out


def investigator_node(
    state: InvestigationState,
    cfg: RiskPilotConfig,
    llm: LLM,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """One LLM turn: ask for a tool (``pending_tool``/``pending_args``) or conclude.

    At the iteration cap no LLM call is made: the run concludes from the
    evidence already gathered. Past the ``deadline``, a failed call, or an
    unusable reply ends the investigation with an ``error``; an unknown tool
    does not (tool_node turns it into evidence).
    """
    inv = cfg.thresholds.investigator
    max_iterations = inv.max_iterations
    if state.get("iteration", 0) >= max_iterations:
        return _stop()
    deadline = state.get("deadline")
    if deadline is not None and clock() >= deadline:
        return _stop(state.get("deadline_reason") or timeout_message(inv.timeout_seconds), timed_out=True)

    errors: list[str] = []
    response = llm.call(render_prompt(state, max_iterations=max_iterations), stage=STAGE, errors=errors)
    if response is None:
        return _stop("LLM call failed: " + ("; ".join(errors) or "no response"))
    reply = response.parsed
    if not isinstance(reply, dict):
        return _stop("investigator reply was not a JSON object", model=response.model)
    action = _label(reply.get("action"))
    if action not in ACTIONS:
        return _stop(
            f"investigator reply has action {reply.get('action')!r}; expected call_tool or conclude",
            model=response.model,
        )

    hypothesis = _label(reply.get("working_hypothesis"))
    confidence = _label(reply.get("working_confidence"))
    turn = {
        "working_hypothesis": hypothesis,
        "working_confidence": confidence,
        "hypothesis_trace": [(hypothesis, confidence)],
        "reasoning": str(reply.get("reasoning") or ""),
        "model": response.model,
    }
    if action == "conclude":
        return _stop(**turn)
    tool = reply.get("tool")
    args = reply.get("args")
    return {
        # Passed on as sent: call_tool reports an unknown tool or bad args.
        "pending_tool": "" if tool is None else str(tool),
        "pending_args": {} if args is None else args,
        **turn,
    }


def call_signature(tool: str, args: Any) -> str:
    """The no-repeat key, ``f"{tool}:{sorted(args.items())}"`` (§9.1)."""
    items = sorted(args.items()) if isinstance(args, dict) else repr(args)
    return f"{tool}:{items}"


def tool_node(state: InvestigationState, cfg: RiskPilotConfig) -> dict:
    """Run the pending tool through `diagnostics.call_tool` and append its result.

    A signature already run ``repeat_call_limit`` times is refused with a
    note instead of being re-run. ``changed_hypothesis`` stays ``None``: the
    LLM hasn't read this result yet.
    """
    tool, args = state["pending_tool"], state["pending_args"]
    sig = call_signature(tool, args)
    iteration = state.get("iteration", 0) + 1
    limit = cfg.thresholds.investigator.repeat_call_limit
    if state.get("called_signatures", []).count(sig) >= limit:
        message = (
            f"Already called {limit}× with these arguments; not run again. "
            "Use different arguments or conclude."
        )
        refusal = ToolCall(
            tool=tool,
            args=dict(args) if isinstance(args, dict) else {},
            result_summary=message,
            result_values={"error": "repeat_call", "message": message},
            changed_hypothesis=None,
            error="repeat_call",
        )
        return {"evidence": [refusal], "iteration": iteration}

    call = diagnostics.call_tool(tool, args, state)
    return {"evidence": [call], "called_signatures": [sig], "iteration": iteration}


def label_efficiency(evidence: list[ToolCall], trace: list[tuple[str, str]]) -> list[ToolCall]:
    """Set ``changed_hypothesis`` on each call (§12.0 "Instrumentation").

    ``trace[i]`` is the (hypothesis, confidence) after LLM turn i. evidence[i]
    was requested in turn i and first read in turn i+1, so it changed the
    hypothesis when ``trace[i + 1] != trace[i]``. A result no turn read (the
    last call before the cap) is ``None``.
    """
    return [
        replace(call, changed_hypothesis=(trace[i + 1] != trace[i]) if i + 1 < len(trace) else None)
        for i, call in enumerate(evidence)
    ]


def timeout_message(seconds: float) -> str:
    return f"timed out: the {seconds:g}s per-investigation budget ran out"


def budget_message(seconds: float, stage: str) -> str:
    """The whole-run budget (§17.1) ran out before or during ``stage``."""
    return f"run budget: the {seconds:g}s whole-run budget ran out at {stage}; remaining LLM stages abandoned"


def investigation_result(
    state: InvestigationState, cfg: RiskPilotConfig, *, model: str | None = None
) -> InvestigationResult:
    """The `InvestigationResult` for a loop state, on every path: concluded, capped or failed.

    On the cap, and on a timeout (``timed_out``), the hypothesis is the
    LLM's latest working one, which it held before reading the last result;
    a timeout is still ``terminated_by="error"``. On any other error (the
    call failed, the reply was unusable) it is ``inconclusive``/``low``. A
    label outside the schema becomes ``inconclusive``/``low``, with a note.
    ``model`` is the fallback when no LLM turn reported one.
    """
    iteration = state.get("iteration", 0)
    reasoning = state.get("reasoning") or ""
    notes = []
    if state.get("error"):
        terminated_by = "error"
        if state.get("timed_out"):
            hypothesis = state.get("working_hypothesis") or "inconclusive"
            confidence = state.get("working_confidence") or "low"
        else:
            hypothesis, confidence = "inconclusive", "low"
        notes.append(f"Investigation stopped: {state['error']}")
    else:
        terminated_by = (
            "iteration_cap" if iteration >= cfg.thresholds.investigator.max_iterations else "concluded"
        )
        hypothesis = state.get("working_hypothesis") or "inconclusive"
        confidence = state.get("working_confidence") or "low"
        if terminated_by == "iteration_cap":
            notes.append(f"Iteration cap reached after {iteration} tool calls.")
    if hypothesis not in HYPOTHESES:
        notes.append(f"Hypothesis {hypothesis!r} is not a valid label; recorded as inconclusive.")
        hypothesis = "inconclusive"
    if confidence not in CONFIDENCES:
        notes.append(f"Confidence {confidence!r} is not a valid label; recorded as low.")
        confidence = "low"

    return InvestigationResult(
        ticker=state["ticker"],
        hypothesis=hypothesis,
        confidence=confidence,
        evidence_chain=label_efficiency(state.get("evidence", []), state.get("hypothesis_trace", [])),
        reasoning=" ".join([reasoning, *notes]).strip(),
        n_iterations=iteration,
        terminated_by=terminated_by,
        model=state.get("model") or model or "",
    )


def conclude_node(state: InvestigationState, cfg: RiskPilotConfig, llm: LLM) -> dict:
    """Write ``result``: `investigation_result` for the final loop state."""
    return {"result": investigation_result(state, cfg, model=getattr(llm, "model", None))}


def investigation_router(state: InvestigationState, cfg: RiskPilotConfig) -> str:
    """``"tools"`` while a tool is pending and under the cap, else ``"conclude"``."""
    if state.get("result") is not None:
        return END
    if state.get("pending_tool") is None:
        return "conclude"
    if state.get("iteration", 0) >= cfg.thresholds.investigator.max_iterations:
        return "conclude"
    return "tools"


# --------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------


def build_investigator(
    cfg: RiskPilotConfig,
    llm: LLM,
    *,
    clock: Callable[[], float] = time.monotonic,
    checkpointer=None,
):
    """The compiled investigator subgraph for ``cfg``, driven by ``llm``.

    Invoke it with a ``Send``-style payload (ticker, trigger, context) and
    ``config={"recursion_limit": cfg.thresholds.investigator.recursion_limit}``;
    the final state's ``result`` is the `InvestigationResult`. ``clock``
    reads the payload's ``deadline``; it must be the clock that set it.
    """
    sub = StateGraph(InvestigationState)
    sub.add_node("investigator", partial(investigator_node, cfg=cfg, llm=llm, clock=clock))
    sub.add_node("tools", partial(tool_node, cfg=cfg))
    sub.add_node("conclude", partial(conclude_node, cfg=cfg, llm=llm))
    sub.set_entry_point("investigator")
    sub.add_conditional_edges(
        "investigator",
        partial(investigation_router, cfg=cfg),
        {"tools": "tools", "conclude": "conclude", END: END},
    )
    sub.add_edge("tools", "investigator")  # ← the cycle
    sub.add_edge("conclude", END)
    return sub.compile(checkpointer=checkpointer)
