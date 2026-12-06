"""T7.2: the eval harness (eval/run_eval.py) and its metrics (eval/eval_metrics.py).

Every LLM is a fake: a scripted pipeline client standing in for claude-cli and
a scripted judge standing in for Groq. Fake prices crash chosen holdings on
chosen dates. A fake clock checks the judge's pacing. No network, no real call.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
import threading
from pathlib import Path

import pytest
import yaml
from test_fanout import NOW, Downloader, commentary_reply, no_network, reply  # noqa: F401  (fixture)

from riskpilot.adapters import market_data as md
from riskpilot.adapters.llm import CallRecord, LLMResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import eval_metrics as em  # noqa: E402
import run_eval  # noqa: E402

HOUSE = {"AAPL": 0.25, "MSFT": 0.25, "NVDA": 0.20, "JPM": 0.15, "XOM": 0.15}
D1, D2, D3 = dt.date(2026, 11, 27), dt.date(2026, 10, 30), dt.date(2026, 9, 30)
CRASH = {D1: {"NVDA"}, D2: {"NVDA", "JPM", "XOM"}}
# The fake investigator's answer per (date, ticker); anything else: market_wide.
ANSWERS = {(D1, "NVDA"): "idiosyncratic", (D2, "XOM"): "regime_change"}


def case(cid, stratum, as_of, expected, known=None, status="reviewed"):
    c = {"id": cid, "stratum": stratum, "weights": dict(HOUSE), "lookback_days": 504, "as_of": as_of,
         "expected": expected, "expected_status": status, "context": f"CONTEXT-SECRET {cid}"}  # fmt: skip
    if known:
        c["known_answer"] = known
    return c


CASES = [
    case("high_vol_nvda", "high_vol", D1, "MARK-NVDA NVDA fell sharply.",
         {"tickers": ["NVDA"], "hypothesis": "idiosyncratic", "basis": "test"}),
    case("random_broad", "random", D2, "MARK-BROAD Several holdings fell together.",
         {"tickers": "any_escalated", "hypothesis": "market_wide", "basis": "test"}),
    case("calm_quiet", "calm", D3, "MARK-QUIET Nothing notable."),
]  # fmt: skip


def write_cases(tmp_path, cases=CASES) -> Path:
    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump(cases, sort_keys=False), encoding="utf-8")
    return path


def make_fetch(tmp_path):
    def fetch(cfg, *, as_of, refresh=False):
        return md.fetch_panel(
            cfg, as_of=as_of, refresh=refresh, cache_dir=tmp_path / "cache" / as_of.isoformat(),
            downloader=Downloader(CRASH.get(as_of, ())), clock=lambda: NOW,
        )  # fmt: skip

    return fetch


class Script:
    """Shared by every pipeline client one test makes: what to fail, what was called."""

    def __init__(self, fail=()):
        self.fail = set(fail)  # {(as_of, stage)}
        self.calls: list[tuple[str, str]] = []  # (as_of, stage)
        self.clients = 0
        self.lock = threading.Lock()


class FakePipeline:
    problem = None

    def __init__(self, script: Script, provider="claude-cli", model="pinned-model"):
        self.script, self.provider, self.model = script, provider, model
        self.records: list[CallRecord] = []
        script.clients += 1

    def describe(self):
        return f"{self.provider} ({self.model})"

    def call(self, prompt, *, stage, errors=None):
        as_of = dt.date.fromisoformat(re.search(r'(?:as_of\)?:? |"as_of": ")(\d{4}-\d{2}-\d{2})', prompt).group(1))
        with self.script.lock:
            self.script.calls.append((as_of, stage))
        if (as_of, stage) in self.script.fail:
            self.records.append(CallRecord(stage, self.model, False, 3, 1.0, None, None, "usage limit", "t", "claude-cli"))
            if errors is not None:
                errors.append(f"llm stage={stage} failed: usage limit")
            return None
        self.records.append(CallRecord(stage, self.model, True, 1, 1.0, 100, 20, None, "t", "claude-cli"))
        if stage == "commentary":
            return reply(commentary_reply(prompt))
        if stage == "reviewer":
            if as_of == D1:
                return reply({"verdict": "commit", "reasoning": "adds a point",
                              "added_observation": "NVDA is the only escalated holding."})  # fmt: skip
            return reply({"verdict": "affirm", "reasoning": "fine"})
        ticker = re.search(r"investigating why (\S+) was flagged", prompt).group(1)
        hyp = ANSWERS.get((as_of, ticker), "market_wide")
        common = {"working_hypothesis": hyp, "working_confidence": "high", "reasoning": ticker}
        if "(none yet)" in prompt:
            args = {"ticker": ticker, "date": as_of.isoformat()}
            return reply({"action": "call_tool", "tool": "recompute_vol", "args": args, **common})
        return reply({"action": "conclude", **common})


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += s


class FakeJudge:
    """Scores 1, except MARK-QUIET alternates 1, 0, 1 (a flip). 800 tokens a call."""

    problem = None

    def __init__(self, clock: FakeClock, fail_at=(), provider="groq", model="judge-model", calls=None):
        self.clock, self.fail_at, self.provider, self.model = clock, set(fail_at), provider, model
        self.calls = calls if calls is not None else []
        self.records = []

    def describe(self):
        return f"{self.provider} ({self.model})"

    def call(self, prompt, *, stage, errors=None):
        self.calls.append((self.clock(), prompt))
        if len(self.calls) in self.fail_at:
            if errors is not None:
                errors.append("llm stage=judge failed: HTTP 429")
            return None
        quiet = sum("MARK-QUIET" in p for _, p in self.calls)
        score = 0 if ("MARK-QUIET" in prompt and quiet == 2) else 1
        obj = {"score": score, "reason": "deciding point"}
        return LLMResponse(json.dumps(obj), obj, self.model, 500, 300, 0.1, 1)


class Harness:
    def __init__(self, tmp_path, *, script=None, judge_fail=(), cases=CASES, judge_model="judge-model"):
        self.tmp = tmp_path
        self.cases_path = write_cases(tmp_path, cases)
        self.script = script or Script()
        self.clock = FakeClock()
        self.judge_calls: list = []
        self.judge_fail, self.judge_model = set(judge_fail), judge_model
        self.lines: list[str] = []
        self.planted = tmp_path / "planted.jsonl"
        self.planted.write_text("", encoding="utf-8")

    def judge_factory(self, cfg, log_path):
        return FakeJudge(self.clock, self.judge_fail, model=self.judge_model, calls=self.judge_calls)

    def pipeline_factory(self, cfg, log_path):
        return FakePipeline(self.script)

    def run(self, *argv, **overrides) -> int:
        kw = dict(
            pipeline_factory=self.pipeline_factory, judge_factory=self.judge_factory,
            fetch=make_fetch(self.tmp), probe=lambda t: True, runs_dir=self.tmp / "runs",
            results_dir=self.tmp, planted_log=self.planted, clock=self.clock, sleep=self.clock.sleep,
            log=self.lines.append,
        )  # fmt: skip
        kw.update(overrides)
        return run_eval.main([*argv, "--cases-file", str(self.cases_path)], **kw)

    def run_dir(self) -> Path:
        (d,) = [p for p in (self.tmp / "runs").iterdir() if not p.name.startswith(".")]
        return d

    def results(self) -> dict:
        (p,) = self.tmp.glob("results_*.json")
        return json.loads(p.read_text(encoding="utf-8"))


def boom(*a, **k):
    raise AssertionError("a dry run built an LLM client")


# --------------------------------------------------------------------------
# Dry run and refusals
# --------------------------------------------------------------------------


def test_dry_run_makes_no_llm_call(tmp_path):
    h = Harness(tmp_path, cases=[*CASES[:2], {**CASES[2], "expected_status": "draft"}])
    assert h.run(pipeline_factory=boom, judge_factory=boom) == 0
    out = "\n".join(h.lines)
    assert "DRY RUN: no LLM call made." in out
    assert "escalated cases: 2/3" in out
    assert "threshold" in out and "miscalibrated backtests alone" in out
    assert "judge: 9 main + 6 ablation = 15 verdicts" in out
    assert "1 case(s) still draft" in out and "calm_quiet" in out
    assert not (tmp_path / "runs").exists()
    assert "NVDA (a)" not in out and "Per-case results hidden" in out  # per-case table hidden by default
    h.lines.clear()
    assert h.run("--show-cases", pipeline_factory=boom, judge_factory=boom) == 0
    assert "NVDA (a)" in "\n".join(h.lines)


def test_live_refuses_drafts(tmp_path):
    h = Harness(tmp_path, cases=[{**CASES[0], "expected_status": "draft"}, *CASES[1:]])
    assert h.run("--live", pipeline_factory=boom, judge_factory=boom) == 1
    assert "not reviewed" in h.lines[-1] and "high_vol_nvda" in h.lines[-1]


@pytest.mark.parametrize(
    "pipeline, judge, why",
    [
        (dict(provider="openrouter"), {}, "claude-cli with CLAUDE_CLI_MODEL pinned"),
        (dict(model=None), {}, "claude-cli with CLAUDE_CLI_MODEL pinned"),
        ({}, dict(provider="claude-cli"), "different model family"),
    ],
)
def test_live_requires_pinned_claude_cli_and_another_judge(tmp_path, pipeline, judge, why):
    h = Harness(tmp_path)
    code = h.run(
        "--live",
        pipeline_factory=lambda cfg, p: FakePipeline(h.script, **pipeline),
        judge_factory=lambda cfg, p: FakeJudge(h.clock, **judge),
    )
    assert code == 1 and why in h.lines[-1] and h.script.calls == []


# --------------------------------------------------------------------------
# A full live run, with fakes
# --------------------------------------------------------------------------


def test_full_run_produces_every_metric(tmp_path):
    h = Harness(tmp_path)
    assert h.run("--live", "--ablation", "--tpm", "2000") == 0
    rd = h.run_dir()
    res = h.results()

    # Pipeline: every case, then the ablation pass on the escalated ones, with no investigator.
    main = {c["id"]: json.loads((rd / "main" / f"{c['id']}.json").read_text()) for c in CASES}
    assert main["high_vol_nvda"]["escalations"][0]["ticker"] == "NVDA"
    assert main["calm_quiet"]["escalations"] == []
    manifest = json.loads((rd / "manifest.json").read_text())
    assert manifest["ablation_ids"] == ["high_vol_nvda", "random_broad"]
    assert manifest["pipeline"] == ["claude-cli", "pinned-model"] and manifest["judge"] == ["groq", "judge-model"]
    ablation_stages = {s for d, s in h.script.calls if d in (D1, D2)}
    assert "investigator" in ablation_stages  # the main pass
    abl = json.loads((rd / "ablation" / "high_vol_nvda.json").read_text())
    assert abl["investigations"] == [] and abl["escalations"][0]["ticker"] == "NVDA"

    # Judge: 3 per case per pass; paced under 2,000 tokens a rolling minute (800 per call).
    assert len(h.judge_calls) == 3 * 3 + 3 * 2
    times = [t for t, _ in h.judge_calls]
    for t in times:
        assert sum(800 for u in times if t - 60 < u <= t) <= 2000
    assert all("MARK-" in p and "[portfolio_summary]" in p for _, p in h.judge_calls)
    assert not any("CONTEXT-SECRET" in p for _, p in h.judge_calls)  # the judge never sees `context`

    # Every §14.3 metric is present.
    for key in ("headline", "by_stratum", "judge_human_agreement", "judge_inter_run_variance",
                "reviewer_base_rates", "reviewer_planted_error_catch_rate", "reviewer_guardrail_correlation",
                "commit_observation_audit", "guardrail_failure_rate", "investigator", "escalation",
                "anomaly_router", "ablation_investigator_off"):  # fmt: skip
        assert key in res, key
    for key in ("tool_call_efficiency", "hypothesis_distribution", "inconclusive_rate", "mean_iterations",
                "terminated_by_cap_rate", "hypothesis_accuracy_known_cases"):  # fmt: skip
        assert key in res["investigator"], key
    assert res["headline"]["text"].startswith("2.66") and res["headline"]["n"] == 3
    assert res["by_stratum"]["calm"]["text"].startswith("0.66")
    assert res["judge_inter_run_variance"]["flipped_cases"] == ["calm_quiet"]
    assert res["escalation"]["cases_escalated"] == "2/3"
    assert res["ablation_investigator_off"]["subset"] == ["high_vol_nvda", "random_broad"]
    assert res["judge_human_agreement"]["pending"]  # the sheet is still blank
    assert res["run"]["partial"] is False

    # Known answers: NVDA idiosyncratic correct; on the broad day NVDA and JPM
    # correct, XOM's regime_change wrong (strict) and half right (lenient).
    acc = res["investigator"]["hypothesis_accuracy_known_cases"]
    assert acc["strict"]["text"] == "3/4 correct · 1 wrong · 0 inconclusive"
    assert acc["by_known_answer"]["idiosyncratic"]["text"] == "1/1 correct · 0 wrong · 0 inconclusive"
    assert acc["lenient"]["score"] == 3.5 and acc["lenient"]["regime_change_on_market_wide"] == 1

    # The blind sheet: written before judging, blank, and with no verdict in it.
    sheet = yaml.safe_load((rd / "hand_scores.yaml").read_text())
    assert len(sheet["hand_scores"]) == 3 and all(s["score"] is None for s in sheet["hand_scores"])
    assert sheet["commit_audit"][0]["observation"] == "NVDA is the only escalated holding."
    assert "deciding point" not in (rd / "hand_scores.yaml").read_text()
    # Nor on screen: the run log never shows a verdict.
    judged = [line for line in h.lines if line.strip().startswith("judged")]
    assert judged and not any(re.search(r"#\d+: [01]\b", line) for line in judged)


def test_report_reads_the_filled_sheet(tmp_path):
    h = Harness(tmp_path)
    assert h.run("--live") == 0
    rd = h.run_dir()
    path = rd / "hand_scores.yaml"
    sheet = yaml.safe_load(path.read_text())
    for s in sheet["hand_scores"]:
        s["score"] = 0 if s["case_id"] == "random_broad" else 1
    for a in sheet["commit_audit"]:
        a["label"] = "restatement"
    path.write_text(yaml.safe_dump(sheet), encoding="utf-8")

    assert h.run("--report", rd.name) == 0
    res = h.results()
    agreement = res["judge_human_agreement"]
    assert agreement["text"] == "2/3" and agreement["disagreements"][0]["case_id"] == "random_broad"
    assert res["commit_observation_audit"]["restatement"] == 1


# --------------------------------------------------------------------------
# Resume
# --------------------------------------------------------------------------


def test_resume_after_a_failed_judge_call(tmp_path):
    h = Harness(tmp_path, judge_fail={4})
    assert h.run("--live") == 2
    assert any("--live --resume" in line for line in h.lines)
    rd = h.run_dir()
    assert len((rd / "judge.jsonl").read_text().splitlines()) == 3  # the first case only
    assert h.results()["run"]["partial"] is True
    pipeline_calls = len(h.script.calls)

    h.judge_fail = set()
    assert h.run("--live", "--resume", rd.name) == 0
    assert len(h.script.calls) == pipeline_calls  # no pipeline rerun
    records = [json.loads(line) for line in (rd / "judge.jsonl").read_text().splitlines()]
    assert sorted((r["case_id"], r["k"]) for r in records) == sorted(
        (c["id"], k) for c in CASES for k in (1, 2, 3)
    )
    assert h.results()["run"]["partial"] is False


def test_resume_after_a_failed_pipeline_call(tmp_path):
    script = Script(fail={(D2, "commentary")})
    h = Harness(tmp_path, script=script)
    assert h.run("--live") == 2
    rd = h.run_dir()
    assert (rd / "main" / "high_vol_nvda.json").exists()
    assert not (rd / "main" / "random_broad.json").exists()
    assert not (rd / "judge.jsonl").exists()  # nothing judged before the pipeline pass completes

    script.fail = set()
    assert h.run("--live", "--resume", rd.name) == 0
    # The failed case reran from a clean log: one line per investigation, not two.
    lines = (rd / "logs" / "main" / "random_broad" / "investigator_log.jsonl").read_text().splitlines()
    assert sorted(json.loads(x)["ticker"] for x in lines) == sorted(CRASH[D2])
    assert len((rd / "judge.jsonl").read_text().splitlines()) == 9


def test_resume_refuses_a_changed_judge(tmp_path):
    h = Harness(tmp_path, judge_fail={1})
    assert h.run("--live") == 2
    h.judge_fail, h.judge_model = set(), "another-model"
    assert h.run("--live", "--resume", h.run_dir().name) == 1
    assert "different judge" in h.lines[-1]


# --------------------------------------------------------------------------
# Judge prompt size and pacing
# --------------------------------------------------------------------------


def test_judge_prompt_stays_well_under_the_token_limit():
    cases = run_eval.load_cases()
    longest = max(cases, key=lambda c: len(c["expected"]))
    prompt = run_eval.render_judge_prompt(longest["expected"], run_eval.synthetic_output())
    assert " ".join(longest["context"].split())[:40] not in prompt  # never the context
    assert run_eval.call_tokens(prompt) <= run_eval.CALL_TOKEN_CAP <= 8000 // 2
    assert run_eval.JUDGE_EXTRA_BODY == {"reasoning_effort": "low", "max_completion_tokens": 1200}


def test_pacer_keeps_each_minute_under_budget():
    clock = FakeClock()
    pacer = run_eval.Pacer(2500, 3.0, clock=clock, sleep=clock.sleep)
    starts = []
    for _ in range(6):
        pacer.wait(1000)
        starts.append(clock())
        pacer.record(1000)
    assert starts[1] - starts[0] >= 3.0  # minimum interval
    for t in starts:
        assert sum(1000 for u in starts if t - 60 < u <= t) <= 2500
    assert starts[2] - starts[0] >= 60  # the third call waits for the window


def test_malformed_verdict_is_retried_once():
    clock = FakeClock()

    class Sloppy(FakeJudge):
        def call(self, prompt, *, stage, errors=None):
            self.calls.append((clock(), prompt))
            obj = {"score": "yes"} if len(self.calls) == 1 else {"score": "1", "reason": "ok"}
            return LLMResponse(json.dumps(obj), obj, "m", 10, 10, 0.1, 1)

    j = Sloppy(clock)
    v = run_eval.judge_once(j, "p", run_eval.Pacer(6000, 0, clock=clock, sleep=clock.sleep))
    assert v["score"] == 1 and v["attempts"] == 2 and "not valid" in j.calls[1][1]


# --------------------------------------------------------------------------
# Metrics, on hand-built records
# --------------------------------------------------------------------------


def test_known_answer_scoring_rules():
    cases = [
        {"id": "a", "known_answer": {"tickers": "any_escalated", "hypothesis": "market_wide"}},
        {"id": "b", "known_answer": {"tickers": ["NVDA"], "hypothesis": "idiosyncratic"}},
        {"id": "c", "known_answer": {"tickers": ["AAPL"], "hypothesis": "idiosyncratic"}},
        {"id": "d", "known_answer": {"tickers": "any_escalated", "hypothesis": "market_wide"}},
    ]
    escalations = {
        "a": [{"ticker": "JPM", "source": "anomaly_high"}, {"ticker": "XOM", "source": "iforest_extreme"},
              {"ticker": "MSFT", "source": "backtest_failure"}, {"ticker": "AAPL", "source": "anomaly_high"}],
        "b": [{"ticker": "NVDA", "source": "anomaly_high"}],
        "c": [],
        "d": [],
    }  # fmt: skip
    inv = {
        "a": {"JPM": {"hypothesis": "market_wide", "terminated_by": "concluded"},
              "XOM": {"hypothesis": "regime_change", "terminated_by": "concluded"},
              "MSFT": {"hypothesis": "market_wide", "terminated_by": "concluded"},
              "AAPL": {"hypothesis": "inconclusive", "terminated_by": "error"}},
        "b": {"NVDA": {"hypothesis": "market_wide", "terminated_by": "iteration_cap"}},
    }  # fmt: skip
    acc = em.known_answer_accuracy(cases, escalations, inv)
    assert acc["strict"]["text"] == "1/4 correct · 2 wrong · 1 inconclusive"
    assert acc["by_known_answer"]["market_wide"]["text"] == "1/3 correct · 1 wrong · 1 inconclusive"
    assert acc["by_known_answer"]["idiosyncratic"]["text"] == "0/1 correct · 1 wrong · 0 inconclusive"
    assert acc["lenient"]["score"] == 1.5 and acc["lenient"]["accuracy"] == 0.375
    buckets = {(u["case_id"], u["ticker"]): u["bucket"] for u in acc["unscored_items"]}
    assert buckets == {("a", "MSFT"): "path_c", ("c", "AAPL"): "not_escalated", ("d", None): "not_escalated"}


def test_phi_and_judge_variance():
    assert em.phi([True, True, False, False], [True, True, False, False])["phi"] == 1.0
    assert em.phi([True, False], [False, False])["phi"] is None  # no variation in one series
    s = em.judge_summary([{"id": "x", "stratum": "calm"}, {"id": "y", "stratum": "calm"}],
                         {"x": [1, 1, 1], "y": [1, 0, 0]})  # fmt: skip
    assert s["headline"]["majority"] == 1 and s["judge_inter_run_variance"]["unanimous"] == "1/2"
    assert s["judge_inter_run_variance"]["mean_variance"] == pytest.approx((0 + 2 / 9) / 2, abs=1e-4)


def test_planted_catch_rate_reads_the_t63_lines():
    lines = [
        {"source": "planted", "case": "fabricated_number", "reviewed": True, "caught": False, "run_id": "r1", "model": "m"},
        {"source": "planted", "case": "fabricated_number", "reviewed": True, "caught": True, "fixed": True, "run_id": "r2", "model": "m"},
        {"source": "planted", "case": "wrong_status", "reviewed": False, "run_id": "r1", "model": "m"},
        {"source": "planted", "case": "clean_1", "reviewed": True, "false_alarm": False, "run_id": "r2", "model": "m"},
        {"source": "graph", "verdict": "affirm"},
    ]  # fmt: skip
    r = em.planted_catch_rate(lines)
    assert (r["caught"], r["fixed"], r["false_alarms"]) == ("1/1", "1/1", "0/1")


def test_planted_catch_rate_counts_controls_by_the_harness_names():
    """eval/planted_errors.py names its clean drafts control_N. They must count
    as controls (false alarms), never as plants: T6.3's runs read 10/10
    caught, 9/10 fixed, 0/2 false alarms, not 10/12 and 0/0."""
    lines = [
        {"source": "planted", "case": "fabricated_number", "verdict": "disagree", "caught": True, "fixed": True, "model": "m"},
        {"source": "planted", "case": "omitted_finding", "verdict": "commit", "caught": True, "fixed": False, "model": "m"},
        {"source": "planted", "case": "control_1", "verdict": "affirm", "caught": None, "fixed": None, "false_alarm": False, "model": "m"},
        {"source": "planted", "case": "control_2", "verdict": "disagree", "caught": None, "fixed": None, "false_alarm": True, "model": "m"},
        {"source": "planted", "case": "control_3", "verdict": None, "false_alarm": False, "model": "m"},  # failed call: unreviewed
    ]  # fmt: skip
    r = em.planted_catch_rate(lines)
    assert (r["caught"], r["fixed"], r["false_alarms"]) == ("2/2", "1/2", "1/2")


def test_ablation_graph_skips_only_the_investigator(tmp_path):
    """investigate=False: escalations still reach the writer (as ESCALATED, none
    INVESTIGATED), and the reviewer, guardrail and correction cycle still run."""
    from test_fanout import AS_OF, CRASHED, TickerLLM
    from test_fanout import make_fetch as fanout_fetch

    from riskpilot.adapters.config_loader import load_config
    from riskpilot.graph import build

    cfg = load_config(benchmark_probe=lambda t: True)
    llm = TickerLLM()
    final = build.run(cfg, as_of=AS_OF, fetch=fanout_fetch(tmp_path), llm=llm, investigate=False)
    assert llm.prompts == [] and final["investigations"] == []
    assert sorted(final["escalated_tickers"]) == sorted(CRASHED)
    assert len(llm.commentary_prompts) == 1 and len(llm.reviewer_prompts) == 1
    assert "INVESTIGATED: none" in llm.commentary_prompts[0]
    assert final["guardrail"] is not None and final["final_commentary"] is not None
