"""T6.4: the self-correction cycle (Design §10.5, requirements §4.6a).

The whole graph on fake prices with a scripted writer and reviewer
(`TickerLLM`), and a fake guardrail: `verify_commentary` is replaced by one
that returns scripted pass/fail reports. No network, no real LLM.
"""

from __future__ import annotations

import dataclasses
import json

import pytest
from test_commentary import GOOD, anomalies, bt, nvda, snapshot  # noqa: F401  (fixtures)
from test_fanout import AS_OF, TickerLLM, cfg, make_fetch, no_network, reply  # noqa: F401  (fixtures)

from riskpilot.agents import commentary, reviewer
from riskpilot.core import guardrail as core_guardrail
from riskpilot.graph.build import build_graph, format_result, initial_state
from riskpilot.graph.routers import correction_router
from riskpilot.models import Claim, GuardrailReport

FAILED_CLAIM = Claim(
    sentence="Portfolio.", asset=None, metric="portfolio_var_95", parsed_value=0.037,
    stated_direction=None, matched_field=None, status="unverified_number",
)  # fmt: skip


def report(passed: bool) -> GuardrailReport:
    claims = [] if passed else [FAILED_CLAIM]
    return GuardrailReport(claims, 0, 0 if passed else 1, 0, 0, 0, 0, passed)


class FakeGuardrail:
    """Scripted results, one per check of the final text; the last repeats.
    Each failure quotes a new figure, so a round never repeats the last one's
    (which would end the cycle) unless ``same`` is set. Draft-only checks (for
    the review log) don't run: no log is passed."""

    def __init__(self, *passed: bool, same: bool = False):
        self.passed = list(passed)
        self.same = same
        self.calls = 0

    def __call__(self, sections, *args, **kwargs):
        i = min(self.calls, len(self.passed) - 1)
        self.calls += 1
        if self.passed[i] or self.same:
            return report(self.passed[i])
        claim = dataclasses.replace(FAILED_CLAIM, parsed_value=(36 + self.calls) / 1000)
        return dataclasses.replace(report(False), claims=[claim])


@pytest.fixture
def fake_guardrail(monkeypatch):
    def install(*passed, **kwargs):
        fake = FakeGuardrail(*passed, **kwargs)
        monkeypatch.setattr(core_guardrail, "verify_commentary", fake)
        return fake

    return install


def with_max(cfg, n):
    return dataclasses.replace(cfg, thresholds=dataclasses.replace(cfg.thresholds, max_corrections=n))


def stages(names):
    return [n for n in names if n in ("write_commentary", "review_commentary", "guardrail_check")]


# --------------------------------------------------------------------------
# The named test
# --------------------------------------------------------------------------


def test_self_correction_max_retries(cfg, tmp_path, fake_guardrail):
    """A guardrail that fails differently every round: exactly 2 retries, then the run ends and
    the final text renders flagged."""
    fake = fake_guardrail(False)
    llm = TickerLLM()
    graph = build_graph(cfg, fetch=make_fetch(tmp_path), llm=llm)
    names = [n for u in graph.stream(initial_state(cfg, AS_OF), stream_mode="updates") for n in u]

    assert cfg.thresholds.max_corrections == 2
    assert stages(names) == ["write_commentary", "review_commentary", "guardrail_check"] * 3
    assert names[-1] == "guardrail_check"  # then END: no fourth round
    assert len(llm.commentary_prompts) == 3 and len(llm.reviewer_prompts) == 3
    assert fake.calls == 3

    first, retry1, retry2 = llm.commentary_prompts
    assert "CORRECTION" not in first
    assert "CORRECTION 1 of 2" in retry1 and "CORRECTION 2 of 2" in retry2
    for retry, figure in ((retry1, "0.037 (3.70%)"), (retry2, "0.038 (3.80%)")):
        # The specific failed claim goes back, with its section, sentence and reason.
        assert f'[portfolio_summary] "Portfolio.": unverified_number: the figure {figure} is not in DATA' in retry
        assert "PREVIOUS COMMENTARY (section name → text)" in retry

    final = graph.invoke(initial_state(cfg, AS_OF))
    assert final["correction_attempts"] == 2
    assert final["guardrail"].passed is False and final["final_commentary"] is not None
    assert "correction_failed" not in final
    assert "guardrail: FAILED, rendered flagged, after 2 correction(s)" in format_result(final)


# --------------------------------------------------------------------------
# The cycle's other paths
# --------------------------------------------------------------------------


def test_correction_stops_once_the_guardrail_passes(cfg, tmp_path, fake_guardrail):
    fake_guardrail(False, True)
    llm = TickerLLM()
    graph = build_graph(cfg, fetch=make_fetch(tmp_path), llm=llm)
    final = graph.invoke(initial_state(cfg, AS_OF))
    assert len(llm.commentary_prompts) == 2 and len(llm.reviewer_prompts) == 2
    assert final["correction_attempts"] == 1 and final["guardrail"].passed
    assert "after 1 correction(s)" in format_result(final)


def test_passing_first_time_never_corrects(cfg, tmp_path, fake_guardrail):
    fake_guardrail(True)
    llm = TickerLLM()
    final = build_graph(cfg, fetch=make_fetch(tmp_path), llm=llm).invoke(initial_state(cfg, AS_OF))
    assert len(llm.commentary_prompts) == 1 and final["correction_attempts"] == 0
    assert "correction(s)" not in format_result(final)


@pytest.mark.parametrize("cap, writer_calls", [(0, 1), (1, 2), (3, 4)])
def test_cap_comes_from_config(cfg, tmp_path, fake_guardrail, cap, writer_calls):
    fake_guardrail(False)
    llm = TickerLLM()
    final = build_graph(with_max(cfg, cap), fetch=make_fetch(tmp_path), llm=llm).invoke(initial_state(cfg, AS_OF))
    assert len(llm.commentary_prompts) == writer_calls and final["correction_attempts"] == cap


class FailingRewriteLLM(TickerLLM):
    """The writer's correction call fails at the adapter (``None``)."""

    def call(self, prompt, *, stage, errors=None):
        if stage == "commentary" and "CORRECTION" in prompt:
            self.commentary_prompts.append(prompt)
            errors.append("llm stage=commentary failed: HTTP 503")
            return None
        return super().call(prompt, stage=stage, errors=errors)


def test_failed_correction_keeps_the_flagged_text(cfg, tmp_path, fake_guardrail):
    fake_guardrail(False)
    llm = FailingRewriteLLM()
    graph = build_graph(cfg, fetch=make_fetch(tmp_path), llm=llm)
    names = [n for u in graph.stream(initial_state(cfg, AS_OF), stream_mode="updates") for n in u]
    assert stages(names) == ["write_commentary", "review_commentary", "guardrail_check", "write_commentary"]
    final = graph.invoke(initial_state(cfg, AS_OF))
    # The last checked text stands, still flagged; nothing was reviewed or checked again.
    assert final["draft"] is not None and final["final_commentary"] is not None
    assert final["guardrail"].passed is False and len(llm.reviewer_prompts) == 2  # one per graph run
    assert final["correction_attempts"] == 1
    assert final["correction_failed"].startswith("correction 1 produced no draft")
    assert "llm stage=commentary failed: HTTP 503" in final["errors"]


def test_review_log_line_per_round(cfg, tmp_path, fake_guardrail):
    from riskpilot.adapters.review_log import ReviewLog

    fake_guardrail(False)
    log = ReviewLog(tmp_path / "reviewer_log.jsonl")
    build_graph(cfg, fetch=make_fetch(tmp_path / "cache"), llm=TickerLLM(), review_log=log).invoke(
        initial_state(cfg, AS_OF)
    )
    records = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert [r["correction_attempt"] for r in records] == [0, 1, 2]
    assert all(r["final_guardrail"]["passed"] is False for r in records)


# --------------------------------------------------------------------------
# The router and the feedback, as units
# --------------------------------------------------------------------------


def test_correction_router(cfg):
    def route(passed, attempts=0, **extra):
        state = {"guardrail": report(passed), "correction_attempts": attempts,
                 "final_commentary": {"portfolio_summary": "Portfolio."}, **extra}  # fmt: skip
        return correction_router(state, cfg)

    assert correction_router({}, cfg) == "end"  # no draft, no check
    assert route(True) == "end"
    assert route(False) == "write_commentary"
    assert route(False, 1) == "write_commentary"
    assert route(False, 2) == "end"
    # The failure isn't in any of the writer's sections: one round, not two.
    other = {"portfolio_summary": "Other."}
    assert route(False, final_commentary=other) == "write_commentary"
    assert route(False, 1, final_commentary=other, correction_failures=()) == "end"
    assert route(False, 1, final_commentary=other, correction_failures=("x",)) == "write_commentary"
    sent = commentary.failure_lines(report(False), {"portfolio_summary": "Portfolio."})
    assert route(False, 1, correction_failures=sent) == "end"  # the same again
    assert route(False, 1, correction_failures=("something else",)) == "write_commentary"


def test_repeated_failures_end_the_cycle(cfg, tmp_path, fake_guardrail):
    """The writer is told once; the same failure coming back ends the run."""
    fake_guardrail(False, same=True)
    llm = TickerLLM()
    final = build_graph(cfg, fetch=make_fetch(tmp_path), llm=llm).invoke(initial_state(cfg, AS_OF))
    assert len(llm.commentary_prompts) == 2 and final["correction_attempts"] == 1
    assert final["guardrail"].passed is False and final["final_commentary"] is not None


# The reviewer's observation on 2020-03-16, verbatim: a sentence starting with a
# pronoun names no data, so check 4 fails it, and the writer can't edit it.
OBSERVATION_0316 = (
    "On 2020-03-16 every holding posted a large loss: NVDA -20.40%, JPM -16.21%, MSFT -15.95%, "
    "AAPL -13.77% and XOM -10.01%. This came alongside portfolio volatility of 29.78%, which rose "
    "with a change of +7.58%."
)


class CommittingLLM(TickerLLM):
    """Commits ``OBSERVATION_0316`` on the first ``commits`` reviews, then affirms."""

    def __init__(self, commits: int = 99):
        super().__init__()
        self.commits = commits

    def call(self, prompt, *, stage, errors=None):
        if stage == "reviewer" and len(self.reviewer_prompts) < self.commits:
            self.reviewer_prompts.append(prompt)
            return reply({"verdict": "commit", "reasoning": "omitted", "added_observation": OBSERVATION_0316})
        return super().call(prompt, stage=stage, errors=errors)


@pytest.fixture
def observation_only_check(monkeypatch):
    """The real check 4 on the reviewer's pronoun sentence, and nothing else:
    the fake run's figures aren't 2020-03-16's."""
    real = core_guardrail.verify_commentary

    def check(sections, snapshot, *args, **kwargs):
        text = sections.get(reviewer.ADDED_OBSERVATION)
        only = {reviewer.ADDED_OBSERVATION: "This " + text.split(". This ")[1]} if text else {}
        return real(only, snapshot, *args, **kwargs)

    monkeypatch.setattr(core_guardrail, "verify_commentary", check)


def test_failure_only_in_the_observation_gets_one_round(cfg, tmp_path, observation_only_check):
    """The writer is sent the reviewer's point once; failing the same way again ends the run."""
    llm = CommittingLLM()
    final = build_graph(cfg, fetch=make_fetch(tmp_path), llm=llm).invoke(initial_state(cfg, AS_OF))
    causal = [c for c in final["guardrail"].claims if c.status == "unsupported_causal"]
    assert [c.note for c in causal] == ['relational claim: "This came" names no figure or metric in the data']
    assert len(llm.commentary_prompts) == 2 and len(llm.reviewer_prompts) == 2
    assert final["correction_attempts"] == 1 and final["guardrail"].passed is False
    assert final["final_commentary"][reviewer.ADDED_OBSERVATION] == OBSERVATION_0316

    retry = llm.commentary_prompts[1]
    assert "CORRECTION 1 of 2" in retry and "REVIEWER'S POINT" in retry and OBSERVATION_0316 in retry
    assert "Your sections passed" in retry and "FAILED CLAIMS" not in retry


def test_the_observation_only_round_can_pass(cfg, tmp_path, observation_only_check):
    llm = CommittingLLM(commits=1)
    final = build_graph(cfg, fetch=make_fetch(tmp_path), llm=llm).invoke(initial_state(cfg, AS_OF))
    assert len(llm.commentary_prompts) == 2
    assert final["correction_attempts"] == 1 and final["guardrail"].passed


def test_feedback_names_each_failed_claim(snapshot, bt, anomalies, nvda):
    """Real guardrail failures from each check, described for the writer."""
    sections = {
        "portfolio_summary": GOOD["portfolio_summary"],
        "AAPL": "AAPL's 95% VaR is 3.10%.",  # NVDA's figure: wrong_asset
        "MSFT": "MSFT's 20-day volatility fell.",  # change is positive: wrong_direction
        "NVDA": "NVDA's 95% VaR is 3.70%. The move was market-wide due to the Fed.",
        reviewer.ADDED_OBSERVATION: "AAPL's VaR is 9.99%.",  # the reviewer's: not sent back
    }
    rep = core_guardrail.verify_commentary(sections, snapshot, bt, anomalies, investigations=[nvda])
    c = commentary.correction_from(rep, sections, ["AAPL", "MSFT", "NVDA"], attempt=1, max_attempts=2)
    assert set(c.previous) == {"portfolio_summary", "AAPL", "MSFT", "NVDA"}
    assert c.failures == (
        '[AAPL] "AAPL\'s 95% VaR is 3.10%.": wrong_asset: the figure 0.031 (3.10%) is NVDA.var_95, '
        "not AAPL's var_95: quote AAPL's own figure",
        '[MSFT] "MSFT\'s 20-day volatility fell.": wrong_direction: says vol_20d fell, but '
        "MSFT.change.vol_20d has the opposite sign",
        '[NVDA] "NVDA\'s 95% VaR is 3.70%.": unverified_number: the figure 0.037 (3.70%) is not in DATA '
        "as NVDA's var_95: quote the DATA figure or remove it",
        '[NVDA] "The move was market-wide due to the Fed.": unsupported_causal: outside event: names Fed, '
        "which no data source in the system supports; describe the move with the data instead",
    )
    text = c.render()
    assert text.startswith("\nCORRECTION 1 of 2\n") and "9.99%" not in text
    # Only the reviewer's observation failed: no claim of the writer's to send.
    only_obs = core_guardrail.verify_commentary(
        {**dict(GOOD["per_asset"]), "portfolio_summary": GOOD["portfolio_summary"],
         reviewer.ADDED_OBSERVATION: "AAPL's VaR is 9.99%."},
        snapshot, bt, anomalies, investigations=[nvda],
    )  # fmt: skip
    c = commentary.correction_from(only_obs, {**GOOD["per_asset"], "portfolio_summary": "P",
                                              reviewer.ADDED_OBSERVATION: "AAPL's VaR is 9.99%."},
                                   ["AAPL", "MSFT", "NVDA"], attempt=2, max_attempts=2)  # fmt: skip
    assert c.failures == () and "Your sections passed" in c.render() and "FAILED CLAIMS" not in c.render()


def test_correction_feedback_reaches_the_prompt(snapshot):
    data = commentary.writer_data(snapshot)
    c = commentary.Correction(1, 2, {"portfolio_summary": "P."}, ('[portfolio_summary] "P.": x',))
    prompt = commentary.render_prompt(data, direction_lag_days=5, correction=c, problems=["bad json"])
    # The correction comes after the schema, and a malformed-reply note after it.
    assert prompt.index("CORRECTION 1 of 2") < prompt.index("YOUR PREVIOUS REPLY WAS REJECTED")
    assert '"portfolio_summary": "P."' in prompt and '- [portfolio_summary] "P.": x' in prompt



def test_correction_carries_the_reviewers_point():
    """A reviewer's accepted `commit` point goes back to the writer, so the
    next draft stops dropping it (eval run 20261206T092808Z: the same
    observation recurred over three rounds)."""
    sections = {"portfolio_summary": "P", "AAPL": "A"}
    point = "AAPL's latest return is -6.56%."
    c = commentary.correction_from(report(False), sections, ["AAPL"], attempt=1, max_attempts=2, observation=point)
    assert c.observation == point and "REVIEWER'S POINT" in c.render() and point in c.render()
    plain = commentary.correction_from(report(False), sections, ["AAPL"], attempt=1, max_attempts=2)
    assert plain.observation is None and "REVIEWER'S POINT" not in plain.render()
