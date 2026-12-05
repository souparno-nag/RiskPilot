"""T3.1: graph state schemas and their reducers (Design §9)."""

from __future__ import annotations

import operator
import typing

from langgraph.graph import END, START, StateGraph

from riskpilot.graph.state import InvestigationState, RiskPilotState

ACCUMULATORS = {
    RiskPilotState: {"anomalies", "investigations", "errors"},
    InvestigationState: {"evidence", "called_signatures", "hypothesis_trace"},
}


def _reducers(schema) -> dict[str, object]:
    hints = typing.get_type_hints(schema, include_extras=True)
    return {
        key: hint.__metadata__[0]
        for key, hint in hints.items()
        if typing.get_origin(hint) is typing.Annotated
    }


def test_accumulator_keys_use_operator_add():
    for schema, keys in ACCUMULATORS.items():
        reducers = _reducers(schema)
        # Exactly these keys accumulate: a stray reducer on, say, `snapshot`
        # would concatenate where an overwrite is meant.
        assert set(reducers) == keys, schema.__name__
        assert all(r is operator.add for r in reducers.values())


def test_parallel_branches_append_not_overwrite():
    """Two branches writing the same step both land, as zscore + iforest will."""

    def start(state):
        return {"errors": ["start"]}

    def zscore(state):
        return {"anomalies": ["z"], "errors": ["z"]}

    def iforest(state):
        return {"anomalies": ["f"], "errors": ["f"]}

    g = StateGraph(RiskPilotState)
    g.add_node("start", start)
    g.add_node("zscore", zscore)
    g.add_node("iforest", iforest)
    g.add_edge(START, "start")
    g.add_edge("start", "zscore")
    g.add_edge("start", "iforest")
    g.add_edge("zscore", END)
    g.add_edge("iforest", END)

    out = g.compile().invoke({"anomalies": [], "errors": []})
    assert sorted(out["anomalies"]) == ["f", "z"]
    assert out["errors"][0] == "start"
    assert sorted(out["errors"][1:]) == ["f", "z"]


def test_undeclared_key_is_dropped():
    """Why every written key must be declared (§9.1 pending_tool/pending_args)."""

    def node(state):
        return {"pending_tool": "check_volume_profile", "not_in_schema": 1}

    g = StateGraph(InvestigationState)
    g.add_node("node", node)
    g.add_edge(START, "node")
    g.add_edge("node", END)

    out = g.compile().invoke({"ticker": "NVDA"})
    assert out["pending_tool"] == "check_volume_profile"
    assert "not_in_schema" not in out
