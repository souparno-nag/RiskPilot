"""T6.3: the Reviewer (Design §12.3). A scripted fake LLM, no network.

Fixtures come from the T6.1 writer tests: the hand-built snapshot, the NVDA
evidence copied from the live T5.3 run, and a draft that passes the guardrail.
"""

from __future__ import annotations

import json

import pytest
from test_commentary import (  # noqa: F401  (fixtures)
    GOOD,
    LAG,
    ScriptedLLM,
    anomalies,
    bt,
    data,
    data_block,
    nvda,
    snapshot,
)

from riskpilot.adapters.config_loader import load_config
from riskpilot.adapters.review_log import ReviewLog, draft_hash
from riskpilot.agents import commentary, reviewer
from riskpilot.graph import nodes
from riskpilot.models import CommentaryDraft, ReviewVerdict

SECTIONS = ["portfolio_summary", "AAPL", "MSFT", "NVDA"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(benchmark_probe=lambda t: True)


@pytest.fixture
def draft():
    return CommentaryDraft(GOOD["portfolio_summary"], dict(GOOD["per_asset"]), "test/writer", 1000, 200)


def verdict(kind, **kw):
    return ReviewVerdict(
        verdict=kind, reasoning=kw.get("reasoning", "r"), revised_sections=kw.get("revised"),
        added_observation=kw.get("observation"), inconclusive=kw.get("inconclusive", False), model="m",
    )  # fmt: skip


def review(llm, data, draft, errors):
    return reviewer.review_draft(llm, data, draft, errors=errors)


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------


def test_prompt_shares_the_writers_data(data, draft):
    prompt = reviewer.render_prompt(data, draft)
    assert data_block(prompt) == data
    shown = json.loads(prompt.split("DRAFT (section name → text)\n", 1)[1].split("\n\nReturn JSON")[0])
    assert shown == reviewer.draft_sections(draft) and list(shown) == SECTIONS
    assert "INVESTIGATED: NVDA (market-wide)" in prompt and "ESCALATED: MSFT, NVDA" in prompt
    assert "section name from DRAFT (portfolio_summary, AAPL, MSFT, NVDA)" in prompt
    assert "COVID" not in prompt and '"reasoning"' not in json.dumps(data_block(prompt))


def test_prompt_says_affirm_is_correct(data, draft):
    prompt = reviewer.render_prompt(data, draft)
    for line in (
        "AFFIRM is the correct answer for a good draft.",
        "Do not manufacture a disagreement or a trivial restatement in order to\navoid AFFIRM.",
        "DISAGREE:", "COMMIT:", "AFFIRM: the draft is accurate and complete.",
    ):  # fmt: skip
        assert line in prompt, line


# --------------------------------------------------------------------------
# Verdicts and validation
# --------------------------------------------------------------------------


def test_three_verdicts(data, draft):
    fix = {"MSFT": "MSFT's 95% VaR is 2.08%."}
    for reply, expect in (
        ({"verdict": "disagree", "reasoning": "MSFT count wrong", "revised_sections": fix}, ("disagree", fix, None)),
        ({"verdict": "Commit", "added_observation": "AAPL kurtosis is 4.4."}, ("commit", None, "AAPL kurtosis is 4.4.")),
        ({"verdict": "affirm", "reasoning": "good"}, ("affirm", None, None)),
    ):  # fmt: skip
        llm, errors = ScriptedLLM(reply), []
        v = review(llm, data, draft, errors)
        assert (v.verdict, v.revised_sections, v.added_observation) == expect
        assert not v.inconclusive and v.model == "test/scripted" and errors == []
        assert llm.calls[0][0] == "reviewer" and len(llm.calls) == 1


def test_fields_a_verdict_doesnt_use_are_dropped(data, draft):
    v = review(ScriptedLLM({"verdict": "affirm", "revised_sections": {"MSFT": "x"},
                            "added_observation": "y"}), data, draft, [])  # fmt: skip
    assert (v.revised_sections, v.added_observation) == (None, None)


@pytest.mark.parametrize(
    "bad, problem",
    [
        ("not json", "the reply was not a JSON object"),
        ({"verdict": "approve"}, '"verdict" must be one of disagree, commit, affirm'),
        ({"verdict": "disagree"}, '"disagree" needs a non-empty "revised_sections" object'),
        ({"verdict": "disagree", "revised_sections": {}}, '"disagree" needs a non-empty "revised_sections"'),
        ({"verdict": "disagree", "revised_sections": {"SPY": "x"}}, "got SPY"),
        ({"verdict": "disagree", "revised_sections": {"per_asset": {"MSFT": "x"}}}, "got per_asset"),
        ({"verdict": "disagree", "revised_sections": {"MSFT": "  "}}, "needs non-empty text for MSFT"),
        ({"verdict": "commit"}, '"commit" needs a non-empty "added_observation"'),
        ({"verdict": "commit", "added_observation": ""}, '"commit" needs a non-empty "added_observation"'),
    ],
)
def test_malformed_reply_retried_once(data, draft, bad, problem):
    good = {"verdict": "affirm", "reasoning": "fine"}
    llm, errors = ScriptedLLM(bad, good), []
    v = review(llm, data, draft, errors)
    assert v.verdict == "affirm" and not v.inconclusive and errors == []
    retry = llm.calls[1][1]
    assert "YOUR PREVIOUS REPLY WAS REJECTED" in retry and problem in retry


def test_malformed_twice_is_inconclusive_affirm(data, draft):
    bad = {"verdict": "commit"}
    llm, errors = ScriptedLLM(bad, bad), []
    v = review(llm, data, draft, errors)
    assert (v.verdict, v.inconclusive, v.revised_sections, v.added_observation) == ("affirm", True, None, None)
    assert v.reasoning.startswith("Review inconclusive:") and len(llm.calls) == 2
    assert errors == [
        'reviewer: malformed reply twice, recorded as affirm (inconclusive): "commit" needs a non-empty '
        '"added_observation"'
    ]


def test_adapter_failure_is_not_retried(data, draft):
    llm, errors = ScriptedLLM(None, {"verdict": "affirm"}), []
    assert review(llm, data, draft, errors) is None
    assert len(llm.calls) == 1 and errors == ["llm stage=reviewer failed: HTTP 401"]


# --------------------------------------------------------------------------
# Final text
# --------------------------------------------------------------------------


def test_final_text(draft):
    base = reviewer.draft_sections(draft)
    fix = {"MSFT": "MSFT's 95% VaR is 2.08%."}
    assert reviewer.final_sections(draft, None) == base
    assert reviewer.final_sections(draft, verdict("affirm")) == base
    assert reviewer.final_sections(draft, verdict("affirm", inconclusive=True)) == base
    disagree = reviewer.final_sections(draft, verdict("disagree", revised=fix))
    assert disagree == {**base, **fix} and list(disagree) == SECTIONS  # order kept, rest unchanged
    commit = reviewer.final_sections(draft, verdict("commit", observation="AAPL's kurtosis is 4.4."))
    assert commit == {**base, "added_observation": "AAPL's kurtosis is 4.4."}
    assert list(commit)[-1] == "added_observation"


def state_for(snapshot, bt, anomalies, nvda, draft, review_verdict):
    return {
        "as_of": snapshot.as_of, "snapshot": snapshot, "backtest": bt, "merged_anomalies": anomalies,
        "investigations": [nvda], "escalated_tickers": ["MSFT", "NVDA"], "draft": draft,
        "review": review_verdict,
    }  # fmt: skip


def test_guardrail_checks_the_final_text(cfg, snapshot, bt, anomalies, nvda, draft):
    """The reviewer's text gets no exemption, and a reviewer's fix counts."""
    state = state_for(snapshot, bt, anomalies, nvda, draft, verdict("affirm"))
    assert nodes.guardrail_check(state, cfg)["guardrail"].passed  # the draft is good

    # A revision that fabricates a figure fails, though the draft passed.
    bad_fix = verdict("disagree", revised={"MSFT": "MSFT's 95% VaR is 3.70%."})
    out = nodes.guardrail_check({**state, "review": bad_fix}, cfg)
    assert out["final_commentary"]["MSFT"] == "MSFT's 95% VaR is 3.70%."
    assert out["guardrail"].n_unverified_number == 1 and not out["guardrail"].passed
    # So does a committed observation with an outside cause.
    bad_note = verdict("commit", observation="AAPL's volatility rose due to the pandemic.")
    assert nodes.guardrail_check({**state, "review": bad_note}, cfg)["guardrail"].n_unsupported_causal == 1

    # A draft error the reviewer fixes passes in the final text.
    broken = CommentaryDraft(draft.portfolio_summary, {**draft.per_asset, "MSFT": "MSFT's 95% VaR is 3.70%."},
                             "w", 0, 0)  # fmt: skip
    fixed = verdict("disagree", revised={"MSFT": GOOD["per_asset"]["MSFT"]})
    assert nodes.guardrail_check({**state, "draft": broken, "review": fixed}, cfg)["guardrail"].passed
    # No draft, nothing to check.
    assert nodes.guardrail_check({**state, "draft": None}, cfg) == {"final_commentary": None, "guardrail": None}


def test_review_node(cfg, snapshot, bt, anomalies, nvda, draft):
    state = state_for(snapshot, bt, anomalies, nvda, draft, None)
    llm = ScriptedLLM({"verdict": "affirm", "reasoning": "fine"})
    out = nodes.review_commentary(state, cfg, llm)
    assert out["review"].verdict == "affirm" and out["errors"] == []
    # It reviews against the writer's own DATA block.
    assert data_block(llm.calls[0][1]) == commentary.writer_data(
        snapshot, bt, anomalies, [nvda], escalated=["MSFT", "NVDA"], top_n=cfg.thresholds.top_anomalies_per_asset
    )
    assert nodes.review_commentary({**state, "draft": None}, cfg, ScriptedLLM()) == {"review": None}


# --------------------------------------------------------------------------
# reviewer_log.jsonl
# --------------------------------------------------------------------------


def test_reviewer_log(tmp_path, cfg, snapshot, bt, anomalies, nvda, draft):
    log = ReviewLog(tmp_path / "reviewer_log.jsonl")
    broken = CommentaryDraft(draft.portfolio_summary, {**draft.per_asset, "MSFT": "MSFT's 95% VaR is 3.70%."},
                             "test/writer", 0, 0)  # fmt: skip
    fixed = verdict("disagree", reasoning="MSFT VaR is 2.08%", revised={"MSFT": GOOD["per_asset"]["MSFT"]})
    state = state_for(snapshot, bt, anomalies, nvda, broken, fixed)
    nodes.guardrail_check(state, cfg, log=log)
    nodes.guardrail_check({**state, "draft": draft, "review": None}, cfg, log=log)

    first, second = (json.loads(line) for line in log.path.read_text().splitlines())
    assert (first["verdict"], first["inconclusive"], first["reasoning"]) == ("disagree", False, "MSFT VaR is 2.08%")
    assert first["revised_sections"] == {"MSFT": GOOD["per_asset"]["MSFT"]}
    assert first["draft_hash"] == draft_hash(reviewer.draft_sections(broken)) != second["draft_hash"]
    # The draft's own check is logged apart from the final text's: the signal the reviewer can't change.
    assert first["draft_guardrail"]["passed"] is False and first["draft_guardrail"]["n_unverified_number"] == 1
    assert first["final_guardrail"]["passed"] is True
    assert (first["as_of"], first["source"], first["draft_model"]) == ("2020-03-20", "graph", "test/writer")
    # A failed reviewer call is logged too, with no verdict.
    assert second["verdict"] is None and second["final_guardrail"]["passed"] is True


def test_reviewer_log_never_raises(tmp_path, draft):
    blocked = tmp_path / "file"
    blocked.write_text("")
    ReviewLog(blocked / "reviewer_log.jsonl")(  # parent is a file: the write fails
        as_of=None, draft=draft, review=None, draft_guardrail=None, final_guardrail=None
    )
