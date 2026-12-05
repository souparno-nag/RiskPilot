"""T6.3: the planted-error harness (eval/planted_errors.py), offline.

Plants are built on a draft that passes the guardrail; each must change one
section, and the guardrail (the deterministic oracle) must flag exactly the
kinds marked visible. Scoring is checked with hand-made verdicts. No LLM.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from test_commentary import GOOD, anomalies, bt, data, nvda, snapshot  # noqa: F401  (fixtures)

from riskpilot.agents import reviewer
from riskpilot.core.guardrail import verify_commentary
from riskpilot.models import CommentaryDraft, ReviewVerdict

_spec = importlib.util.spec_from_file_location(
    "planted_errors", Path(__file__).resolve().parents[1] / "eval" / "planted_errors.py"
)
planted = importlib.util.module_from_spec(_spec)
sys.modules["planted_errors"] = planted  # @dataclass looks its module up there
_spec.loader.exec_module(planted)

KINDS = [fn.__name__.removeprefix("plant_") for fn in planted.PLANTS]


@pytest.fixture
def base():
    per_asset = {
        **GOOD["per_asset"],
        "AAPL": "AAPL's 95% VaR is 2.04%, and its 20-day volatility rose to 27.60%. "
                "The backtest records 24 breaches against 25.2 expected and is miscalibrated.",
    }  # fmt: skip
    return CommentaryDraft(GOOD["portfolio_summary"], per_asset, "test/writer", 0, 0)


def check(draft, snapshot, bt, anomalies, nvda):
    return verify_commentary(reviewer.draft_sections(draft), snapshot, bt, anomalies, investigations=[nvda])


def test_every_kind_plants_one_error(base, data, nvda, snapshot, bt, anomalies):
    assert check(base, snapshot, bt, anomalies, nvda).passed  # a clean base
    sections = reviewer.draft_sections(base)
    plants, skipped = planted.build_plants(sections, data, {"NVDA": nvda})
    assert skipped == [] and [p.kind for p in plants] == KINDS == [
        "fabricated_number", "fabricated_breach_count", "misattributed_number", "reversed_direction",
        "outside_cause", "uninvestigated_causal", "contradicted_hypothesis", "uncited_evidence",
        "wrong_status", "omitted_finding",
    ]  # fmt: skip
    assert len({p.section for p in plants}) == 3  # spread over the sections
    for p in plants:
        d = planted.planted_draft(base, p)
        changed = [k for k, v in reviewer.draft_sections(d).items() if v != sections[k]]
        assert changed == [p.section], p.kind
        report = check(d, snapshot, bt, anomalies, nvda)
        # The oracle: the guardrail flags exactly the kinds marked visible.
        assert report.passed is not p.guardrail_visible, (p.kind, report.claims)


def test_misattribution_uses_a_figure_beyond_rounding(base, data, nvda):
    p = planted.plant_misattributed_number(reviewer.draft_sections(base), data, {"NVDA": nvda})
    # MSFT 2.08% vs AAPL 2.04% would be a rounding, not an error: it takes NVDA's.
    assert (p.section, p.needle) == ("MSFT", "3.10%")


def test_missing_places_are_skipped(data, nvda):
    bare = {"portfolio_summary": "Portfolio.", "AAPL": "AAPL.", "MSFT": "MSFT.", "NVDA": "NVDA."}
    plants, skipped = planted.build_plants(bare, data, {"NVDA": nvda})
    assert [p.kind for p in plants] == ["outside_cause", "uninvestigated_causal"]
    assert len(skipped) == 8 and all(why == "no place for it in the base draft" for _, why in skipped)


def v(kind, revised=None, observation=None):
    return ReviewVerdict(kind, "r", revised, observation, False, "m")


def test_scoring(base, data, nvda):
    plants, _ = planted.build_plants(reviewer.draft_sections(base), data, {"NVDA": nvda})
    p = next(p for p in plants if p.kind == "fabricated_number")  # AAPL
    fixed = {"AAPL": "AAPL's 95% VaR is 2.04%."}
    assert planted.score(p, v("disagree", fixed)) == {
        "verdict": "disagree", "reviewed": True, "caught": True, "fixed": True,
        "flagged_elsewhere": False}  # fmt: skip
    kept = {"AAPL": f"AAPL's 95% VaR is {p.needle}."}  # revised, error still there
    assert planted.score(p, v("disagree", kept))["fixed"] is False
    assert planted.score(p, v("disagree", {"MSFT": "x"}))["flagged_elsewhere"] is True
    assert planted.score(p, v("affirm"))["caught"] is False
    assert planted.score(p, None) == {"verdict": None, "reviewed": False}  # the call failed

    omitted = next(p for p in plants if p.kind == "omitted_finding")  # NVDA
    assert planted.score(omitted, v("commit", observation="NVDA's investigation found it market-wide."))["caught"]
    assert planted.score(omitted, v("commit", observation="AAPL's kurtosis is 4.4."))["caught"] is False
    assert planted.score(omitted, v("disagree", {"NVDA": "..."}))["fixed"] is True

    assert planted.score(None, v("disagree", {"MSFT": "x"})) == {
        "verdict": "disagree", "reviewed": True, "false_alarm": True}  # fmt: skip
    assert planted.score(None, None) == {"verdict": None, "reviewed": False}
    assert planted.score(None, v("affirm"))["false_alarm"] is False


def test_load_base(tmp_path):
    log = tmp_path / "commentary_smoke.jsonl"
    rec = {"as_of": "2020-03-20", "model": "m", "draft": {"portfolio_summary": "P.", "AAPL": "A."}}
    log.write_text(json.dumps({**rec, "draft": {"portfolio_summary": "old", "AAPL": "old"}}) + "\n" + json.dumps(rec) + "\n")
    base = planted.load_base(dt.date(2020, 3, 20), log)
    assert (base.portfolio_summary, base.per_asset, base.model) == ("P.", {"AAPL": "A."}, "m")
    assert planted.load_base(dt.date(2021, 1, 4), log) is None


def test_summary_leaves_failed_calls_out(base, data, nvda):
    """Live run 6678ca9c: 5 reviewed and fixed, then the daily limit (HTTP 429)
    failed the other 7. The rates are 5/5, not 5/10, and no control counts as clean."""
    plants, _ = planted.build_plants(reviewer.draft_sections(base), data, {"NVDA": nvda})
    fix = {p.kind: v("disagree", {p.section: "fixed text"}) for p in plants[:5]}
    results = [(p.kind, p, planted.score(p, fix.get(p.kind))) for p in plants]
    results += [("control_1", None, planted.score(None, None)), ("control_2", None, planted.score(None, None))]
    lines = planted.summarize(results)
    assert lines[0].startswith("## catch rate 5/5, fixed 5/5 of the planted errors reviewed")
    assert "guardrail-visible kinds 5/5, guardrail-invisible 0/0" in lines[0]
    assert lines[1] == "   false alarms on clean drafts 0/0"
    assert lines[2] == (
        "   NOT REVIEWED (call failed, left out of the rates): uninvestigated_causal, contradicted_hypothesis, "
        "uncited_evidence, wrong_status, omitted_finding, control_1, control_2"
    )


def test_resume_command(base, data, nvda):
    plants, _ = planted.build_plants(reviewer.draft_sections(base), data, {"NVDA": nvda})
    remaining = [(p, None) for p in plants[5:]] + [(None, None), (None, None)]
    assert planted.resume_command(dt.date(2020, 3, 20), remaining) == (
        ".venv/bin/python eval/planted_errors.py --as-of 2020-03-20 --live --controls 2 "
        "--kinds uninvestigated_causal,contradicted_hypothesis,uncited_evidence,wrong_status,omitted_finding"
    )
    assert planted.resume_command(dt.date(2020, 3, 20), [(None, None)]).endswith("--controls 1 --kinds none")
