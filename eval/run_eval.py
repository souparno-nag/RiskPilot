"""The eval harness (design §14, tasks T7.2): pipeline on every case, LLM judge 3x.

The rules it applies are pre-registered in eval/README.md. In order:

1. **Pipeline pass.** Each case in eval/cases.yaml runs through the whole graph
   on ``claude-cli`` with ``CLAUDE_CLI_MODEL`` pinned (the run refuses
   otherwise), with the investigation and review logs written per case under
   ``eval/runs/<run_id>/logs/``. ``--ablation`` adds a second pass with the
   Investigator disabled, on every case the first pass escalated.
2. **Hand-scoring sheet.** Before any judging, ``hand_scores.yaml`` is
   written: a fixed sample of 6 cases (``random.Random(42)``) with expected
   text and output, plus every reviewer ``commit`` observation, all blank.
   It never shows a judge verdict. Fill it in before opening the results.
3. **Judge pass.** Each case's final commentary is judged 3 times by
   ``JUDGE_PROVIDER``/``JUDGE_MODEL`` (binary rubric,
   ``riskpilot/prompts/judge.txt``). Each prompt plus its completion cap
   stays under ``CALL_TOKEN_CAP``. Calls are paced so the tokens used in any
   rolling minute, reasoning tokens included, stay under ``--tpm``.
4. **Results.** ``eval/results_<run_id>.json``: every metric of design §14.3,
   computed from the transcripts, the per-case logs and the judge records
   (`eval_metrics`). ``--report RUN_ID`` recomputes it, e.g. after
   the hand-scoring sheet is filled.

**Failed calls.** Any failed LLM call (pipeline or judge) stops the run. The
case in progress is discarded (its logs are cleared when it reruns), and the
resume command is printed: ``--live --resume RUN_ID`` reruns only what
isn't done. A resume refuses if the cases file, or a provider or model,
changed since the run started.

**Default is a dry run**: the deterministic half of every case (market data,
risk, backtest, anomalies, escalation; no LLM), the anomaly router's split
with a ``fat_tail_kurtosis`` sweep, the call counts a live run would make,
and the judge prompt's size against the token limits.

    .venv/bin/python eval/run_eval.py                       # dry run
    .venv/bin/python eval/run_eval.py --live --ablation     # the full run
    .venv/bin/python eval/run_eval.py --live --resume 20261207T090000Z
    .venv/bin/python eval/run_eval.py --report 20261207T090000Z
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import functools
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import eval_metrics as em  # noqa: E402

from riskpilot.adapters import config_loader  # noqa: E402
from riskpilot.adapters.investigation_log import InvestigationLog, jsonable  # noqa: E402
from riskpilot.adapters.llm import LLMClient, usage_by_stage  # noqa: E402
from riskpilot.adapters.review_log import ReviewLog, guardrail_summary  # noqa: E402
from riskpilot.graph import build, nodes  # noqa: E402

CASES_PATH = ROOT / "eval" / "cases.yaml"
THRESHOLDS_PATH = ROOT / "config" / "thresholds.yaml"
RUNS_DIR = ROOT / "eval" / "runs"
RESULTS_DIR = ROOT / "eval"
MAIN_REVIEWER_LOG = ROOT / "eval" / "reviewer_log.jsonl"  # the T6.3 planted-error lines
JUDGE_PROMPT = ROOT / "riskpilot" / "prompts" / "judge.txt"

JUDGE_PASSES = 3
# Groq gpt-oss: low reasoning effort and a completion cap keep each call's
# tokens (reasoning included) small and bounded.
JUDGE_EXTRA_BODY = {"reasoning_effort": "low", "max_completion_tokens": 1200}
# Groq's free per-minute token limit for this model is reportedly about 8,000
# (not confirmed from an official source). Pace to 6,000 per rolling minute,
# and keep each call (prompt estimate + completion cap) under half the limit.
TPM_BUDGET = 6000
CALL_TOKEN_CAP = 4000
MIN_CALL_INTERVAL_S = 3.0
CHARS_PER_TOKEN = 3.5  # conservative for English prose with figures
HAND_SCORE_N, HAND_SCORE_SEED = 6, 42
SCORED_STATUS = "reviewed"

PipelineFactory = Callable[[config_loader.RiskPilotConfig, Path], Any]
JudgeFactory = Callable[[config_loader.RiskPilotConfig, Path], Any]


def default_pipeline_factory(cfg, log_path):
    return LLMClient.from_config(cfg, log_path=log_path)


def default_judge_factory(cfg, log_path):
    return LLMClient.from_config(cfg, role="judge", log_path=log_path, extra_body=dict(JUDGE_EXTRA_BODY))


class Stop(Exception):
    """A failed call or a refused precondition: the run stops here."""


# --------------------------------------------------------------------------
# Cases and configs
# --------------------------------------------------------------------------


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_config(case: Mapping, thresholds: Mapping, probe) -> config_loader.RiskPilotConfig:
    portfolio = {k: case[k] for k in ("weights", "lookback_days", "as_of")}
    return config_loader.build_config(portfolio, thresholds, benchmark_probe=probe)


def escalation_records(state: Mapping) -> list[dict]:
    return [
        {"ticker": e.ticker, "source": e.source, "path": em.PATH_OF_SOURCE.get(e.source), "priority": e.priority}
        for e in state.get("escalations") or []
    ]


def router_inputs(state: Mapping) -> dict | None:
    """What `anomaly_method_router` read (design §11.2), and what it chose."""
    snap, bt = state.get("snapshot"), state.get("backtest") or {}
    if snap is None:
        return None
    kurts = {t: a.excess_kurtosis for t, a in snap.per_asset.items() if a.excess_kurtosis == a.excess_kurtosis}
    top = max(kurts, key=kurts.get) if kurts else None
    return {
        "max_kurtosis": None if top is None else round(float(kurts[top]), 3),
        "max_kurtosis_ticker": top,
        "miscalibrated": any(r.status == "miscalibrated" for r in bt.values()),
        "miscalibrated_tickers": [t for t, r in bt.items() if r.status == "miscalibrated"],
        "min_observations": min(a.n_observations for a in snap.per_asset.values()),
        "branch": state.get("anomaly_method"),
    }


def call_estimate(n_escalated: int, max_iterations: int, max_corrections: int, investigate: bool = True) -> dict:
    """Pipeline LLM calls for one case: least, typical, most.

    Least: one turn per investigation, writer and reviewer once. Typical (the
    2026-12-06 March 2020 timing runs): about 3 turns per investigation and
    one correction round. Most: every investigation at the cap, and every
    round (1 + max_corrections) with a writer and a reviewer retry.
    """
    k = n_escalated if investigate else 0
    rounds = 1 + max_corrections
    return {"min": k + 2, "typical": 3 * k + 4, "max": max_iterations * k + rounds * 4}


# --------------------------------------------------------------------------
# Run directory
# --------------------------------------------------------------------------


class RunDir:
    def __init__(self, runs_dir: Path, run_id: str):
        self.run_id = run_id
        self.path = Path(runs_dir) / run_id

    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    def manifest(self) -> dict:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def write_manifest(self, m: dict) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    def transcript_path(self, pass_name: str, case_id: str) -> Path:
        return self.path / pass_name / f"{case_id}.json"

    def transcript(self, pass_name: str, case_id: str) -> dict | None:
        p = self.transcript_path(pass_name, case_id)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def logs_dir(self, pass_name: str, case_id: str) -> Path:
        return self.path / "logs" / pass_name / case_id

    @property
    def judge_path(self) -> Path:
        return self.path / "judge.jsonl"

    def judge_records(self) -> list[dict]:
        return read_jsonl(self.judge_path)

    @property
    def sheet_path(self) -> Path:
        return self.path / "hand_scores.yaml"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(jsonable(record), sort_keys=True) + "\n")


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


# --------------------------------------------------------------------------
# Pipeline pass
# --------------------------------------------------------------------------


def transcript(case: Mapping, pass_name: str, state: Mapping, client, elapsed: float) -> dict:
    draft, review, report = state.get("draft"), state.get("review"), state.get("guardrail")
    return jsonable({
        "case_id": case["id"],
        "pass": pass_name,
        "stratum": case["stratum"],
        "as_of": case["as_of"],
        "provider": client.provider,
        "model": (draft.model if draft else None) or client.model,
        "elapsed_s": round(elapsed, 2),
        "usage": usage_by_stage(client.records),
        "escalations": escalation_records(state),
        "router": router_inputs(state),
        "investigations": state.get("investigations") or [],
        "draft": draft,
        "review": review,
        "final_commentary": state.get("final_commentary"),
        "guardrail": guardrail_summary(report),
        "failed_claims": [c for c in (report.claims if report else []) if c.status != "verified"],
        "correction_attempts": state.get("correction_attempts", 0),
        "correction_failed": state.get("correction_failed"),
        "budget_exhausted": state.get("budget_exhausted"),
        "errors": state.get("errors") or [],
    })  # fmt: skip


def run_case(case, pass_name, rd: RunDir, thresholds, probe, fetch, pipeline_factory, budget: bool) -> dict:
    """One case through the whole graph. Raises `Stop` on any failed LLM call."""
    cfg = case_config(case, thresholds, probe)
    logs = rd.logs_dir(pass_name, case["id"])
    shutil.rmtree(logs, ignore_errors=True)  # a rerun after a failure starts clean
    logs.mkdir(parents=True)
    client = pipeline_factory(cfg, logs / "llm_calls.jsonl")
    start = time.monotonic()
    try:
        state = build.run(
            cfg,
            as_of=case["as_of"],
            fetch=fetch,
            llm=client,
            investigation_log=InvestigationLog(logs / "investigator_log.jsonl"),
            review_log=ReviewLog(logs / "reviewer_log.jsonl"),
            budget=build.budget_seconds(cfg) if budget else None,
            investigate=pass_name == "main",
        )
    except Exception as e:
        raise Stop(f"{pass_name} {case['id']}: the pipeline raised {type(e).__name__}: {e}") from e
    failed = [r for r in client.records if not r.ok]
    if failed:
        raise Stop(f"{pass_name} {case['id']}: {len(failed)} failed {failed[0].stage} call(s): {failed[0].error}")
    record = transcript(case, pass_name, state, client, time.monotonic() - start)
    path = rd.transcript_path(pass_name, case["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return record


# --------------------------------------------------------------------------
# Judge
# --------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def output_text(final: Mapping[str, str]) -> str:
    parts = []
    for key, text in final.items():
        label = "reviewer's added observation" if key == "added_observation" else key
        parts.append(f"[{label}]\n{text}")
    return "\n\n".join(parts)


def render_judge_prompt(expected: str, final: Mapping[str, str]) -> str:
    template = JUDGE_PROMPT.read_text(encoding="utf-8")
    return template.replace("{expected}", " ".join(expected.split())).replace("{output}", output_text(final))


def call_tokens(prompt: str) -> int:
    """The most one judge call can use: the prompt estimate plus the completion cap."""
    return estimate_tokens(prompt) + int(JUDGE_EXTRA_BODY["max_completion_tokens"])


class Pacer:
    """Keeps the tokens of the calls started in any rolling 60 s under ``tpm``,
    with at least ``min_interval`` seconds between calls."""

    def __init__(self, tpm: int, min_interval: float, clock=time.monotonic, sleep=time.sleep):
        self.tpm, self.min_interval, self.clock, self.sleep = tpm, min_interval, clock, sleep
        self.window: collections.deque[tuple[float, int]] = collections.deque()
        self.last: float | None = None
        self.waited = 0.0

    def wait(self, estimate: int) -> None:
        while True:
            now = self.clock()
            while self.window and now - self.window[0][0] >= 60:
                self.window.popleft()
            used = sum(t for _, t in self.window)
            gap = 0.0 if self.last is None else self.min_interval - (now - self.last)
            over = self.window and used + estimate > self.tpm
            if gap <= 0 and not over:
                return
            pause = max(gap, (self.window[0][0] + 60 - now) if over else 0.0, 0.1)
            self.sleep(pause)
            self.waited += pause

    def record(self, tokens: int) -> None:
        now = self.clock()
        self.window.append((now, tokens))
        self.last = now


def _parse_verdict(parsed: Any) -> tuple[int, str] | None:
    if not isinstance(parsed, dict):
        return None
    score = parsed.get("score")
    if isinstance(score, str) and score.strip() in ("0", "1"):
        score = int(score.strip())
    if isinstance(score, bool) or score not in (0, 1):
        return None
    reason = parsed.get("reason")
    return int(score), reason if isinstance(reason, str) else ""


def judge_once(client, prompt: str, pacer: Pacer) -> dict:
    """One judge verdict; one retry on an unusable reply. Raises `Stop` on a failed call."""
    asked = prompt
    used = 0
    for attempt in (1, 2):
        estimate = call_tokens(asked)
        if estimate > CALL_TOKEN_CAP:
            raise Stop(f"a judge prompt would use up to {estimate} tokens, over the {CALL_TOKEN_CAP} cap")
        pacer.wait(estimate)
        errors: list[str] = []
        response = client.call(asked, stage="judge", errors=errors)
        if response is None:
            pacer.record(estimate)
            raise Stop("judge call failed: " + ("; ".join(errors) or "no response"))
        tokens = (response.prompt_tokens or 0) + (response.completion_tokens or 0) or estimate
        pacer.record(tokens)
        used += tokens
        verdict = _parse_verdict(response.parsed)
        if verdict is not None:
            return {"score": verdict[0], "reason": verdict[1], "model": response.model,
                    "tokens": used, "attempts": attempt}  # fmt: skip
        asked = prompt + '\n\nYour previous reply was not valid. Return JSON only: {"score": 0 or 1, "reason": "..."}'
    raise Stop("the judge gave no usable verdict twice (JSON with score 0 or 1)")


def judge_pass(cases, pass_name, ids, rd: RunDir, judge, pacer: Pacer, log=print) -> None:
    done = {(r["case_id"], r["k"]) for r in rd.judge_records() if r["pass"] == pass_name}
    by_id = {c["id"]: c for c in cases}
    for cid in ids:
        t = rd.transcript(pass_name, cid)
        for k in range(1, JUDGE_PASSES + 1):
            if (cid, k) in done:
                continue
            base = {"case_id": cid, "pass": pass_name, "k": k,
                    "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}  # fmt: skip
            if not t or not t.get("final_commentary"):
                append_jsonl(rd.judge_path, {**base, "score": 0, "source": "rule",
                                             "reason": "no checked commentary to judge"})  # fmt: skip
                continue
            prompt = render_judge_prompt(by_id[cid]["expected"], t["final_commentary"])
            v = judge_once(judge, prompt, pacer)
            append_jsonl(rd.judge_path, {**base, **v, "source": "judge"})
            # No verdict on screen: the owner hand-scores blind after the run.
            log(f"  judged {pass_name} {cid} #{k} ({v['tokens']} tokens)")


# --------------------------------------------------------------------------
# Hand-scoring sheet (blind)
# --------------------------------------------------------------------------

SHEET_HEADER = """\
# BLIND HAND-SCORING SHEET (design §14.2, eval/README.md)
# Fill this in BEFORE opening eval/results_<run_id>.json or judge.jsonl.
#
# hand_scores: for each case, set `score` to 1 if `output` contains every
#   point of `expected` without contradicting it (the judge's binary rubric,
#   riskpilot/prompts/judge.txt), else 0. Optional points ("may", "if") don't
#   fail by their absence. `note` is free text.
# commit_audit: for each reviewer `commit`, set `label` to `substantive` (a
#   real observation the draft missed) or `restatement` (says again what the
#   draft or DATA already plainly showed).
# Then: .venv/bin/python eval/run_eval.py --report {run_id}
"""


def hand_score_cases(case_ids: Sequence[str]) -> list[str]:
    return random.Random(HAND_SCORE_SEED).sample(sorted(case_ids), min(HAND_SCORE_N, len(case_ids)))


def commit_observations(rd: RunDir, case_ids: Sequence[str]) -> list[dict]:
    out = []
    for cid in case_ids:
        for r in read_jsonl(rd.logs_dir("main", cid) / "reviewer_log.jsonl"):
            if r.get("verdict") == "commit" and r.get("added_observation"):
                out.append({"case_id": cid, "round": r.get("correction_attempt", 0),
                            "observation": r["added_observation"], "label": None})  # fmt: skip
    return out


def write_sheet(rd: RunDir, cases: Sequence[Mapping]) -> None:
    if rd.sheet_path.exists():
        return  # never overwrite the owner's scores
    by_id = {c["id"]: c for c in cases}
    ids = [c["id"] for c in cases if rd.transcript("main", c["id"])]
    sheet = {
        "hand_scores": [
            {
                "case_id": cid,
                "expected": " ".join(by_id[cid]["expected"].split()),
                "output": output_text(rd.transcript("main", cid).get("final_commentary") or {})
                or "(no commentary)",
                "score": None,
                "note": "",
            }
            for cid in hand_score_cases(ids)
        ],
        "commit_audit": commit_observations(rd, ids),
    }
    body = yaml.safe_dump(sheet, sort_keys=False, allow_unicode=True, width=100)
    rd.sheet_path.write_text(SHEET_HEADER.format(run_id=rd.run_id) + "\n" + body, encoding="utf-8")


def read_sheet(rd: RunDir) -> dict:
    if not rd.sheet_path.exists():
        return {}
    return yaml.safe_load(rd.sheet_path.read_text(encoding="utf-8")) or {}


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


def build_results(rd: RunDir, cases: Sequence[Mapping], cfg, planted_log: Path = MAIN_REVIEWER_LOG) -> dict:
    m = rd.manifest()
    selected = [c for c in cases if c["id"] in m["case_ids"]]
    main = {c["id"]: rd.transcript("main", c["id"]) for c in selected}
    main = {k: v for k, v in main.items() if v}
    judge = rd.judge_records()
    scores = em.case_scores(judge, "main")
    summary = em.judge_summary(selected, scores)

    inv_lines, rev_lines, investigations = [], [], {}
    for cid in main:
        inv = read_jsonl(rd.logs_dir("main", cid) / "investigator_log.jsonl")
        inv_lines += inv
        investigations[cid] = em.latest_by_ticker(inv)
        rev_lines += read_jsonl(rd.logs_dir("main", cid) / "reviewer_log.jsonl")
    escalations = {cid: t["escalations"] for cid, t in main.items()}

    with_text = [t for t in main.values() if t.get("final_commentary")]
    failed_guardrail = [t["case_id"] for t in with_text if t["guardrail"] and not t["guardrail"]["passed"]]

    sheet = read_sheet(rd)
    hand = {h["case_id"]: h.get("score") for h in sheet.get("hand_scores") or []}
    audit = collections.Counter(a.get("label") for a in sheet.get("commit_audit") or [])

    ablation = None
    if m.get("ablation"):
        off_scores = em.case_scores(judge, "ablation")
        subset = [cid for cid in m.get("ablation_ids") or [] if cid in off_scores and cid in scores]
        on = sum(sum(scores[c]) / len(scores[c]) for c in subset)
        off = sum(sum(off_scores[c]) / len(off_scores[c]) for c in subset)
        ablation = {
            "subset": subset,
            "on": f"{on:g}/{len(subset)}",
            "off": f"{off:g}/{len(subset)}",
            "text": f"{off:g}/{len(subset)} (vs {on:g}/{len(subset)} on)",
            "per_case_off": {c: off_scores[c] for c in subset},
        }

    th = cfg.thresholds
    router = {cid: t["router"] for cid, t in main.items() if t.get("router")}
    sweep = [em.router_split(router, x, th.min_observations) for x in (th.fat_tail_kurtosis, 6, 10, 15, 20, 30)]
    reviewer = em.reviewer_metrics(rev_lines)
    return jsonable({
        "run": {**m, "results_built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "partial": len(main) < len(selected) or any(len(scores.get(c, [])) < JUDGE_PASSES for c in main)},
        "headline": summary["headline"],
        "by_stratum": summary["by_stratum"],
        "judge_human_agreement": em.agreement(hand, em.majority_verdicts(scores)) if hand else "pending",
        "judge_inter_run_variance": summary["judge_inter_run_variance"],
        **reviewer,
        "reviewer_planted_error_catch_rate": em.planted_catch_rate(read_jsonl(planted_log)),
        "commit_observation_audit": (
            {"substantive": audit.get("substantive", 0), "restatement": audit.get("restatement", 0),
             "unlabelled": audit.get(None, 0), "n": sum(audit.values())}
            if sheet else "pending"
        ),  # fmt: skip
        "guardrail_failure_rate": {
            "rate": em._rate(len(failed_guardrail), len(with_text)),
            "failed_cases": failed_guardrail,
            "cases_without_commentary": [cid for cid, t in main.items() if not t.get("final_commentary")],
        },
        "investigator": {
            **em.investigator_metrics(inv_lines, th.investigator.max_iterations),
            "hypothesis_accuracy_known_cases": em.known_answer_accuracy(selected, escalations, investigations),
        },
        "escalation": em.escalation_metrics(escalations, len(main)),
        "anomaly_router": {"configured": sweep[0], "sweep": sweep[1:]},
        "ablation_investigator_off": ablation,
        "per_case": {cid: {"judge": summary["per_case"].get(cid), "elapsed_s": t["elapsed_s"],
                           "escalated": [e["ticker"] for e in t["escalations"]],
                           "corrections": t["correction_attempts"],
                           "guardrail_passed": (t["guardrail"] or {}).get("passed")}
                     for cid, t in main.items()},  # fmt: skip
        "latency_s": {"total_pipeline": round(sum(t["elapsed_s"] for t in main.values()), 1)},
    })  # fmt: skip


def write_results(rd: RunDir, cases, cfg, results_dir: Path, planted_log: Path = MAIN_REVIEWER_LOG) -> Path:
    results = build_results(rd, cases, cfg, planted_log)
    path = Path(results_dir) / f"results_{rd.run_id}.json"
    path.write_text(json.dumps(results, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------


def synthetic_output() -> dict[str, str]:
    """A long but realistic final text (the writer's limits, plus a reviewer
    observation), to size the judge prompt before any real output exists."""
    sentence = "AAPL's 20-day volatility is 101.77% after rising by +70.35%, well above its 60-day level of 62.86%. "
    sections = {k: sentence * 4 for k in ("portfolio_summary", "AAPL", "MSFT", "NVDA", "JPM", "XOM")}
    return {**sections, "added_observation": sentence * 2}


def dry_run(cases, thresholds, probe, fetch, log=print, show_cases: bool = False) -> int:
    """Aggregates only, unless ``show_cases``: the per-case table is system
    output, and the owner reviews the expected summaries without seeing it
    (eval/README.md)."""
    drafts = [c["id"] for c in cases if c.get("expected_status") != SCORED_STATUS]
    base = case_config(cases[0], thresholds, probe)
    th = base.thresholds
    rows, router = [], {}
    for case in cases:
        cfg = case_config(case, thresholds, probe)
        state = build.run(cfg, as_of=case["as_of"], fetch=fetch)
        esc = escalation_records(state)
        r = router_inputs(state)
        if r:
            router[case["id"]] = r
        rows.append((case, esc, r, state.get("errors") or []))

    if show_cases:
        log(f"{'case':38} {'as_of':10} {'router':7} {'max kurt':>14}  miscal  escalated (path)")
    for case, esc, r, errors in rows if show_cases else []:
        kurt = "-" if not r else f"{r['max_kurtosis']} {r['max_kurtosis_ticker']}"
        miscal = "-" if not r else ("yes" if r["miscalibrated"] else "no")
        escs = ", ".join(f"{e['ticker']} ({e['path']})" for e in esc) or "none"
        log(f"{case['id']:38} {case['as_of']!s:10} {(r or {}).get('branch') or '-':7} {kurt:>14}  {miscal:6}  {escs}")
        for e in errors:
            log(f"    ERROR {e}")

    escalations = {case["id"]: esc for case, esc, _, _ in rows}
    em_esc = em.escalation_metrics(escalations, len(cases))
    log(f"\nescalated cases: {em_esc['cases_escalated']} (Done-when needs >= 5); tickers by path "
        f"{em_esc['by_path_tickers']}; cases by path {em_esc['by_path_cases']}")  # fmt: skip

    log(f"\nanomaly router (fat_tail_kurtosis = {th.fat_tail_kurtosis:g} in config):")
    for x in sorted({th.fat_tail_kurtosis, 6, 8, 10, 12, 15, 20, 30, math.inf}):
        s = em.router_split(router, x, th.min_observations)
        log(f"  threshold {x:>5g}: both {s['both']:>5}, zscore {s['zscore']:>5}"
            f"{'' if s['discriminates'] else '   (one branch > 85%)'}")  # fmt: skip
    miscal = sum(r["miscalibrated"] for r in router.values())
    log(f"  miscalibrated backtests alone send {miscal}/{len(router)} cases to 'both' at any threshold")

    est = collections.Counter()
    ablation_ids = [cid for cid, es in escalations.items() if es]
    for cid, es in escalations.items():
        for k, v in call_estimate(len(es), th.investigator.max_iterations, th.max_corrections).items():
            est[k] += v
    abl = collections.Counter()
    for cid in ablation_ids:
        for k, v in call_estimate(len(escalations[cid]), th.investigator.max_iterations, th.max_corrections,
                                  investigate=False).items():  # fmt: skip
            abl[k] += v
    judge_main = JUDGE_PASSES * len(cases)
    judge_abl = JUDGE_PASSES * len(ablation_ids)
    longest = max(cases, key=lambda c: len(c["expected"]))
    prompt = render_judge_prompt(longest["expected"], synthetic_output())
    per_call = call_tokens(prompt)
    log(f"\nA live run would make (pipeline on claude-cli; judge on JUDGE_PROVIDER/JUDGE_MODEL):")
    log(f"  pipeline, main pass ({len(cases)} cases): {est['min']} least, ~{est['typical']} typical, {est['max']} most")
    log(f"  pipeline, --ablation pass ({len(ablation_ids)} escalated cases): {abl['min']} least, "
        f"~{abl['typical']} typical, {abl['max']} most")  # fmt: skip
    log(f"  judge: {judge_main} main + {judge_abl} ablation = {judge_main + judge_abl} verdicts "
        f"(up to twice as many calls if replies are malformed; none for a case without commentary)")  # fmt: skip
    log(f"  judge prompt, longest case with a long output: ~{estimate_tokens(prompt)} tokens + "
        f"{JUDGE_EXTRA_BODY['max_completion_tokens']} completion cap = {per_call} (cap {CALL_TOKEN_CAP}); "
        f"pacing to {TPM_BUDGET} tokens/min")  # fmt: skip
    log(f"  hand-scoring sheet: {', '.join(hand_score_cases([c['id'] for c in cases]))}")
    if not show_cases:
        log("\nPer-case results hidden (--show-cases shows them): keep them out of the expected-summary review.")
    if drafts:
        log(f"\n{len(drafts)} case(s) still draft: --live refuses until every case is 'reviewed': {', '.join(drafts)}")
    log("\nDRY RUN: no LLM call made.")
    return 0


# --------------------------------------------------------------------------
# Live run
# --------------------------------------------------------------------------


def check_clients(pipeline, judge) -> None:
    if pipeline.problem:
        raise Stop(f"pipeline LLM not configured: {pipeline.problem}")
    if pipeline.provider != "claude-cli" or not pipeline.model:
        raise Stop(
            f"the eval pipeline runs on claude-cli with CLAUDE_CLI_MODEL pinned; got {pipeline.describe()}. "
            "Set LLM_PROVIDER=claude-cli and CLAUDE_CLI_MODEL in .env"
        )
    if judge.problem:
        raise Stop(f"judge LLM not configured: {judge.problem}")
    if judge.provider == "claude-cli":
        raise Stop("the judge must be a different model family from the pipeline: not claude-cli")


def live(args, cases, cases_path: Path, thresholds, probe, fetch, pipeline_factory, judge_factory,
         runs_dir: Path, results_dir: Path, planted_log: Path, clock, sleep, log=print) -> int:  # fmt: skip
    drafts = [c["id"] for c in cases if c.get("expected_status") != SCORED_STATUS]
    if drafts:
        raise Stop(f"{len(drafts)} case(s) are not reviewed (eval/README.md: no run with a draft): {', '.join(drafts)}")
    if args.cases:
        wanted = args.cases.split(",")
        unknown = set(wanted) - {c["id"] for c in cases}
        if unknown:
            raise Stop(f"unknown case ids: {', '.join(sorted(unknown))}")
    base = case_config(cases[0], thresholds, probe)
    probe_dir = Path(runs_dir) / ".client-check"
    pipeline = pipeline_factory(base, probe_dir / "llm_calls.jsonl")
    judge = judge_factory(base, probe_dir / "judge_calls.jsonl")
    check_clients(pipeline, judge)

    if args.resume:
        rd = RunDir(runs_dir, args.resume)
        if not rd.manifest_path.exists():
            raise Stop(f"no run {args.resume} in {runs_dir}")
        m = rd.manifest()
        now = {"cases_sha256": file_hash(cases_path), "pipeline": [pipeline.provider, pipeline.model],
               "judge": [judge.provider, judge.model]}  # fmt: skip
        changed = [k for k, v in now.items() if m[k] != v]
        if changed:
            raise Stop(f"run {rd.run_id} started with a different {', '.join(changed)}: start a new run")
    else:
        run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rd = RunDir(runs_dir, run_id)
        ids = args.cases.split(",") if args.cases else [c["id"] for c in cases]
        m = {
            "run_id": run_id,
            "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "cases_file": str(cases_path),
            "cases_sha256": file_hash(cases_path),
            "case_ids": ids,
            "pipeline": [pipeline.provider, pipeline.model],
            "judge": [judge.provider, judge.model],
            "judge_passes": JUDGE_PASSES,
            "judge_extra_body": JUDGE_EXTRA_BODY,
            "tpm_budget": args.tpm,
            "budget": bool(args.budget),
            "ablation": bool(args.ablation),
            "note": "Results describe the claude-cli pipeline named here, not the free model the hosted demo uses.",
        }
        rd.write_manifest(m)
    log(f"run {rd.run_id}: pipeline {pipeline.describe()}, judge {judge.describe()}")
    selected = [c for c in cases if c["id"] in m["case_ids"]]

    def stop(msg: str) -> int:
        log(f"\nSTOPPED: {msg}")
        log(f"Nothing after this point ran. Resume with:\n  .venv/bin/python eval/run_eval.py --live --resume {rd.run_id}")
        return 2

    try:
        for case in selected:
            if rd.transcript("main", case["id"]) is None:
                t = run_case(case, "main", rd, thresholds, probe, fetch, pipeline_factory, m["budget"])
                log(f"  pipeline main {case['id']}: {t['elapsed_s']} s, escalated "
                    f"{[e['ticker'] for e in t['escalations']]}, guardrail {(t['guardrail'] or {}).get('passed')}")  # fmt: skip
        if m["ablation"]:
            if "ablation_ids" not in m:
                m["ablation_ids"] = [c["id"] for c in selected if rd.transcript("main", c["id"])["escalations"]]
                rd.write_manifest(m)
            for case in selected:
                if case["id"] in m["ablation_ids"] and rd.transcript("ablation", case["id"]) is None:
                    t = run_case(case, "ablation", rd, thresholds, probe, fetch, pipeline_factory, m["budget"])
                    log(f"  pipeline ablation {case['id']}: {t['elapsed_s']} s")
        write_sheet(rd, selected)  # before any judging: blind
        pacer = Pacer(m["tpm_budget"], MIN_CALL_INTERVAL_S, clock=clock, sleep=sleep)
        judge_client = judge_factory(base, rd.path / "judge_calls.jsonl")
        judge_pass(selected, "main", [c["id"] for c in selected], rd, judge_client, pacer, log)
        if m["ablation"]:
            judge_pass(selected, "ablation", m["ablation_ids"], rd, judge_client, pacer, log)
    except Stop as e:
        write_results(rd, cases, base, results_dir, planted_log)
        return stop(str(e))

    path = write_results(rd, cases, base, results_dir, planted_log)
    log(f"\nresults: {path}\nhand-scoring sheet (fill before opening the results): {rd.sheet_path}")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    *,
    pipeline_factory: PipelineFactory = default_pipeline_factory,
    judge_factory: JudgeFactory = default_judge_factory,
    fetch: nodes.Fetch = nodes.default_fetch,
    probe=None,
    runs_dir: Path = RUNS_DIR,
    results_dir: Path = RESULTS_DIR,
    planted_log: Path = MAIN_REVIEWER_LOG,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="make the LLM calls (pipeline + judge)")
    parser.add_argument("--ablation", action="store_true", help="also run escalated cases with the Investigator off")
    parser.add_argument("--resume", metavar="RUN_ID", help="continue a stopped run")
    parser.add_argument("--report", metavar="RUN_ID", help="rebuild a run's results (no LLM call)")
    parser.add_argument("--cases", help="comma-separated case ids (a partial run, marked partial)")
    parser.add_argument("--cases-file", type=Path, default=CASES_PATH)
    parser.add_argument("--budget", action="store_true", help="apply the 180 s run budget (default: off)")
    parser.add_argument("--tpm", type=int, default=TPM_BUDGET, help="judge tokens per rolling minute")
    parser.add_argument("--show-cases", action="store_true", help="dry run: print the per-case table")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases_file)
    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    if probe is None:  # one real check of the benchmark, not one per case
        probe = functools.lru_cache(maxsize=None)(config_loader.yfinance_benchmark_probe)
    try:
        if args.report:
            rd = RunDir(runs_dir, args.report)
            if not rd.manifest_path.exists():
                raise Stop(f"no run {args.report} in {runs_dir}")
            path = write_results(rd, cases, case_config(cases[0], thresholds, probe), results_dir, planted_log)
            log(f"results: {path}")
            return 0
        if not args.live:
            return dry_run(cases, thresholds, probe, fetch, log, show_cases=args.show_cases)
        return live(args, cases, args.cases_file, thresholds, probe, fetch, pipeline_factory, judge_factory,
                    Path(runs_dir), Path(results_dir), Path(planted_log), clock, sleep, log)  # fmt: skip
    except Stop as e:
        log(f"REFUSED: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
